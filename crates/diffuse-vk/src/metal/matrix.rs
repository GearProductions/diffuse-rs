//! Metal 4 tensor operations. One SIMD group owns a tile, including the
//! activation and residual update. A convolution walks the window in place.
use super::Shader;
use anyhow::{Result, bail, ensure};
use diffuse_spirv::{
    Elem,
    attention::Attention,
    gemm::{Gemm, Plus},
    nearby::{CELL, Nearby},
    sparse::{BLOCK, Sparse},
    window::Window,
};
use std::fmt::Write;

fn scalar(t: Elem) -> Result<&'static str> {
    Ok(match t {
        Elem::Bf16 => "bfloat",
        Elem::F16 => "half",
        Elem::F32 => "float",
        _ => bail!("unsupported Metal product type {t:?}"),
    })
}
const HEADER: &str = r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp;
using namespace mpp::tensor_ops;
"#;

pub(super) fn product(g: Gemm, affine: bool) -> Result<Shader> {
    ensure!(g.a == g.w && !g.row_scales && g.k.is_multiple_of(16), "unsupported Metal product {g:?}");
    if g.k > 65535 {
        return wide(g);
    }
    let (a, c) = (scalar(g.a)?, scalar(g.out)?);
    let mut args = vec![(a, "x"), (a, "w"), (c, "y")];
    let mut post = String::new();
    if let Some(plus) = g.plus {
        args.push((c, "res"));
        if let Plus::Gated(at) = plus {
            args.push((c, "gate"));
            match g.levels {
                Some(apart) => writeln!(post, "float mult = float(gate[{at}+col+levels[row]*{apart}]);")?,
                None => writeln!(post, "float mult = float(gate[{at}+col]);")?,
            }
        }
    }
    if g.bias {
        args.push((c, "bias"));
    }
    if g.scales {
        args.push(("float", "scales"));
        post.push_str("z *= scales[col+W0];\n");
    }
    if g.levels.is_some() {
        args.push(("uint", "levels"));
    }
    if g.bias {
        post.push_str("z += float(bias[col]);\n");
    }
    if let Some(plus) = g.plus {
        match plus {
            Plus::Start => {}
            Plus::Gated(_) if g.bias => post.push_str("z=float(bfloat(float(bfloat(z))*mult));\n"),
            Plus::Gated(_) => post.push_str("z*=mult;\n"),
        }
        post.push_str("z+=float(res[(row+LEAD)*N+col]);\n");
    }
    if (g.gelu || g.silu) && g.bias {
        post.push_str("z=float(bfloat(z));\n");
    }
    if g.tanh && (g.gelu || g.pair > 0) {
        // The cubic argument overflows Metal's fast tanh in Gemma 4.
        // At +/-10 the result has already rounded to +/-1 in f32.
        post.push_str("z *= 0.5f*(1.f+tanh(clamp(0.79788456f*z*(1.f+0.044715f*z*z),-10.f,10.f)));\n");
    } else if g.gelu {
        // erf(z/sqrt(2)), Abramowitz and Stegun 7.1.26.
        post.push_str("float t=1.f/(1.f+0.2316419f*abs(z));float e=t*(0.254829592f+t*(-0.284496736f+t*(1.421413741f+t*(-1.453152027f+t*1.061405429f))))*exp(-0.5f*z*z);z*=0.5f*(1.f+copysign(1.f-e,z));\n");
    } else if g.situ {
        // MOSS-Image's capped gate: `z` is the hidden number, `up[i]` (the pair's second sum) its gate.
        post.push_str("float hold=up[i];z=25.f*tanh(z/25.f)*4.f*tanh(clamp(hold/4.f,-10.f,10.f))/(1.f+exp(-hold));\n");
    } else if g.pair != 0 || g.silu {
        post.push_str("z/=1.f+exp(-z);\n");
    }
    let (m, n, k) = (g.m, g.n, g.k);
    let (tm, tn) = (32, 32);
    let gm = if m >= 128 && n.is_multiple_of(128) {
        4
    } else if m.is_multiple_of(64) && n.is_multiple_of(64) {
        2
    } else {
        1
    };
    // A wide group shares its input tile across twice as many outputs.
    // Neighbouring groups visit adjacent rows to reuse the weights.
    let dense = gm == 4 && n.is_multiple_of(256) && k.is_multiple_of(128);
    let gn = if dense { 8 } else { gm };
    let stripe = if dense && m.is_multiple_of(256) { 2 } else { 1 };
    let depth = if dense && k.is_multiple_of(512) {
        512
    } else if k.is_multiple_of(256) {
        256
    } else if k.is_multiple_of(64) {
        64
    } else if k.is_multiple_of(32) {
        32
    } else {
        16
    };
    let barrier = if depth == 512 { 1 } else { 2 };
    let mut second = String::new();
    if g.pair != 0 {
        write!(
            second,
            r#"auto up=op.get_destination_cooperative_tensor<decltype(left),decltype(right),float>();
    for(ushort i=0;i<up.get_capacity();i++)up[i]=0.f;
    #pragma clang loop unroll(disable)
    for(int j=0;j<K;j+=BK){{
        if(j%(BK*{barrier})==0) threadgroup_barrier(mem_flags::mem_none);
        auto other=tensor(w+(n0+W0+{})*K+j,dextents<int,2>{{BK,cols}},array<int,2>{{1,K}});
        auto u=tensor(x+first*K+j,dextents<int,2>{{BK,rows}},array<int,2>{{1,K}});
        op.run(u,other,up);
    }}"#,
            g.pair
        )?;
        if !g.situ {
            post.push_str("z *= up[i];\n");
        }
    }
    let (mut taps, mut lead, mut delta, mut weight) = (1, 0, "0".to_string(), "tap".to_string());
    if let Some(conv) = g.conv {
        let win = conv.window;
        taps = conv.taps();
        let per = win.taps();
        if conv.step > 0 {
            delta = format!("tap/{per}*{}+tap%{per}*{}", conv.plane, conv.step);
            weight = format!("tap%{per}");
        } else {
            let im = conv.image;
            lead = im.lead();
            delta = format!("tap/{per}*{}+({}+tap%{per}/{})*{}+{}+tap%{}", im.pixels(), win.y, win.width, im.row, win.x, win.width);
            writeln!(post, "uint pixel=row%{};if(pixel/{}-1u>={}u||pixel%{}-1u>={}u) z=0.f;", im.pixels(), im.row, im.height, im.row, im.width)?;
        }
    }
    if affine {
        args[1] = ("uint", "bits");
        args.extend([("bfloat", "qscale"), ("bfloat", "qbias")]);
    }
    let mut source = String::from(HEADER);
    source.push_str("kernel void compute(");
    for (i, (ty, name)) in args.iter().enumerate() {
        writeln!(source, "device {ty}* {name} [[buffer({i})]],")?;
    }
    let stride = if g.out_stride == 0 { g.n } else { g.out_stride };
    if affine {
        ensure!(
            m == 128 && n.is_multiple_of(32) && k.is_multiple_of(128) && g.pair == 0 && g.w_at == 0 && g.conv.is_none() && g.w == Elem::Bf16,
            "unsupported Q4 product"
        );
        write!(
            source,
            r#"uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]]){{
    constexpr int M={m},N={n},K={k},W0=0,LEAD=0;
    uint m0=simd*32,n0=group*32;
    constexpr auto desc=matmul2d_descriptor(32,32,128,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroup> op;
    threadgroup bfloat tile[32*128];
    auto left=tensor(x+m0*K,dextents<int,2>{{K,32}},array<int,2>{{1,K}});
    auto right=tensor(tile,dextents<int,2>{{128,32}});
    auto acc=op.get_destination_cooperative_tensor<decltype(left),decltype(right),float>();
    for(ushort i=0;i<acc.get_capacity();i++) acc[i]=0.f;
    #pragma clang loop unroll(disable)
    for(uint j=0;j<K;j+=128){{
        // Each lane expands four words of eight weights. The four SIMD
        // groups use the same columns across different rows of the input.
        #pragma clang loop unroll(full)
        for(uint word=lane;word<512;word+=128){{
            uint at=((n0+word/16)*K+j)/8+word%16;
            uint q=bits[at];
            float s=float(qscale[at/8]),b=float(qbias[at/8]);
            for(uint i=0;i<8;i++)tile[8*word+i]=bfloat(float((q>>(4*i))&15)*s+b);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto a=tensor(x+m0*K+j,dextents<int,2>{{128,32}},array<int,2>{{1,K}});
        op.run(a,right,acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
"#
        )?;
    } else {
        write!(
            source,
            r#"uint2 block [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]]){{
    constexpr int M={m},N={n},K={k},W0={},LEAD={lead},R={tm},C={tn};
    int m0=((block.y*{stripe}+block.x%{stripe})*{gm}+simd/{gn})*R;
    int n0=(block.x/{stripe}*{gn}+simd%{gn})*C;
    // A partial group must still reach every barrier. Inactive SIMD
    // groups read a valid tile, but have no output rows to store.
    int first=min(m0,M-1);
    int rows=min(R,M-first),cols=min(C,N-n0);
    constexpr int BK = {depth};
    constexpr auto desc=matmul2d_descriptor(R,C,BK,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroup> op;
    auto left=tensor(x+first*K,dextents<int,2>{{K,rows}},array<int,2>{{1,K}});
    auto right=tensor(w+(n0+W0)*K,dextents<int,2>{{K,cols}},array<int,2>{{1,K}});
    auto acc=op.get_destination_cooperative_tensor<decltype(left),decltype(right),float>();
    for(ushort i=0;i<acc.get_capacity();i++) acc[i]=0.f;
    #pragma clang loop unroll(disable)
    for(int t=0;t<{taps}*(K/BK);t++){{
        if(t%{barrier}==0) threadgroup_barrier(mem_flags::mem_none); int tap=t/(K/BK), offset=t%(K/BK)*BK;
        auto a=tensor(x+(first+({delta}))*K+offset,dextents<int,2>{{BK,rows}},array<int,2>{{1,K}});
        auto b=tensor(w+(n0+W0+({weight})*N)*K+offset,dextents<int,2>{{BK,cols}},array<int,2>{{1,K}});
        op.run(a,b,acc);
    }}
    {second}
"#,
            g.w_at
        )?;
    }
    write!(
        source,
        r#"
    for(ushort i=0;i<acc.get_capacity();i++){{
        auto pos=acc.get_multidimensional_index(i);
        uint col=n0+pos[0], row=m0+pos[1];
        if(row<M && col<N){{
            float z=acc[i];
            {post}
            y[(row+LEAD)*{stride}+{}+col]={c}(z);
        }}
    }}
}}"#,
        g.out_at
    )?;
    if affine {
        return Ok(Shader { source, grid: Some([n / 32, 1, 1]), threads: 128 });
    }
    Ok(Shader { source, grid: Some([n.div_ceil(tn * gn) * stripe, m.div_ceil(tm * gm * stripe), 1]), threads: 32 * gm * gn })
}

// Both attention walks rescale the previous sum and output when a tile
// raises the row maximum. Keep the two products and the reduction identical.
const ONLINE_START: &str = r#"
    constexpr auto dot=matmul2d_descriptor(R,T,D,false,true,false);
    constexpr auto weighted=matmul2d_descriptor(R,PART,T,false,false,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dot,execution_simdgroup> qk;
    matmul2d<weighted,execution_simdgroup> pv;
    auto query=tensor(q,dextents<int,2>{D,rows},array<int,2>{1,QS});
    auto values=tensor(v,dextents<int,2>{PART,T},array<int,2>{1,KS});
    auto result=pv.get_destination_cooperative_tensor<decltype(query),decltype(values),float>();
    auto high=qk.get_row_reduction_destination_cooperative_tensor<decltype(query),decltype(query),float>();
    auto sum=qk.get_row_reduction_destination_cooperative_tensor<decltype(query),decltype(query),float>();
    for(ushort i=0;i<high.get_capacity();i++){high[i]=-1.e30f;sum[i]=0;}
    for(ushort i=0;i<result.get_capacity();i++)result[i]=0;
"#;

const ONLINE_UPDATE: &str = r#"
        auto factor=qk.get_row_reduction_destination_cooperative_tensor<decltype(query),decltype(query),float>();
        auto next=qk.get_row_reduction_destination_cooperative_tensor<decltype(query),decltype(query),float>();
        reduce_rows(scores,next,reduction_operation::max,-1.e30f);
        for(ushort i=0;i<high.get_capacity();i++){
            next[i]=max(high[i],next[i]);
            factor[i]=exp(high[i]-next[i]);
            high[i]=next[i];
        }
        for(auto it=scores.begin();it!=scores.end();it++){
            *it=exp(*it-*high.map_iterator(it));
        }

        for(ushort i=0;i<scores.get_capacity();i++){
            auto pos=scores.get_multidimensional_index(i);
            tile[pos[1]*T+pos[0]]=bfloat(scores[i]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto p=tensor(tile,dextents<int,2>{T,R});
        auto part=qk.get_row_reduction_destination_cooperative_tensor<decltype(query),decltype(query),float>();
        reduce_rows(scores,part);
        for(ushort i=0;i<high.get_capacity();i++)sum[i]=factor[i]*sum[i]+part[i];
        for(auto it=result.begin();it!=result.end();it++)*it*=*factor.map_iterator(it);
        pv.run(p,val,result);simdgroup_barrier(mem_flags::mem_threadgroup);"#;

/// Online softmax in a SIMD group. The two products share their tile of
/// scores through threadgroup memory. No quadratic allocation.
pub(super) fn attention(a: Attention) -> Result<Shader> {
    ensure!(a.elem == Elem::Bf16 && !a.int8 && a.dim.is_multiple_of(16), "unsupported Metal attention {a:?}");
    let groups = if !a.causal && a.parts == 1 && a.tokens.is_multiple_of(128) { 8 } else { 2 };
    let kv = if a.kv_stride == 0 { a.stride } else { a.kv_stride };
    let limit = if a.limit { ", device uint* valid [[buffer(4)]]" } else { "" };
    let count = if a.limit { "min(valid[0],uint(S))" } else { "uint(S)" };
    let source = format!(
        r#"{HEADER}
kernel void compute(device bfloat* q [[buffer(0)]],device bfloat* k [[buffer(1)]],
    device bfloat* v [[buffer(2)]],device bfloat* out [[buffer(3)]]{limit},
    uint simd [[simdgroup_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]){{
    constexpr int Q={},S={},D={},PART={},QS={},KS={kv},OS={},P={},G={},R=16,T=32;
    constexpr bool CAUSAL={};
    constexpr float SCALE={}f;
    uint h=group.y/P, off=group.y%P*PART, qs=(group.x*{groups}+simd)*R;
    if(qs>=Q)return;
    int rows=Q%R==0?R:min(R,Q-int(qs));
    q+=qs*QS+h*D+{};
    k+=h/G*D+{};
    v+=h/G*D+off+{};
    out+=qs*OS+h*D+off+{};
    uint end={count};
    if(CAUSAL) end=min(end,qs+R);
{ONLINE_START}
    threadgroup bfloat scratch[R*T*{groups}]; threadgroup bfloat* tile=scratch+R*T*simd;
    for(uint base=0;base<end;base+=T){{
        auto key=tensor(k+base*KS,dextents<int,2>{{D,T}},array<int,2>{{1,KS}});
        auto val=tensor(v+base*KS,dextents<int,2>{{PART,T}},array<int,2>{{1,KS}});
        auto scores=qk.get_destination_cooperative_tensor<decltype(query),decltype(key),float>();
        qk.run(query,key,scores);
        for(ushort i=0;i<scores.get_capacity();i++){{
            auto pos=scores.get_multidimensional_index(i);
            uint col=base+pos[0];
            scores[i]=col<end && (!CAUSAL||col<=qs+pos[1])?scores[i]*SCALE:-1.e30f;
        }}
{ONLINE_UPDATE}
    }}
    for(auto it=result.begin();it!=result.end();it++)*it/=*sum.map_iterator(it);
    for(ushort i=0;i<result.get_capacity();i++){{
        auto pos=result.get_multidimensional_index(i);
        if(pos[1]<rows)out[pos[1]*OS+pos[0]]=bfloat(result[i]);
    }}
}}"#,
        a.tokens,
        a.keys_count(),
        a.parts * a.dim,
        a.dim,
        a.stride,
        a.out_stride,
        a.parts,
        a.kv_group,
        a.causal,
        format_args!("{:.10}", a.scale),
        a.q_at,
        a.k_at,
        a.v_at,
        a.out_offset
    );
    ensure!((a.keys_count() + a.slack()).is_multiple_of(32), "Metal attention requires keys padded to 32");
    Ok(Shader { source, grid: Some([a.tokens.div_ceil(16 * groups), a.heads * a.parts, 1]), threads: 32 * groups })
}

/// Dot products of each head's block means, left unscaled for the
/// shared threshold and linked-list pass. Four SIMD groups own 64 rows.
pub(super) fn sparse_scores(a: Sparse) -> Result<Shader> {
    ensure!(a.elem == Elem::Bf16, "unsupported Metal sparse scores {a:?}");
    let source = format!(
        r#"{HEADER}
kernel void compute(device bfloat* means [[buffer(0)]],device float* map [[buffer(1)]],
    uint simd [[simdgroup_index_in_threadgroup]], uint3 group [[threadgroup_position_in_grid]]){{
    constexpr int R=16,T=32,D={},W={},B={},M={};
    uint row=group.y*{BLOCK}+simd*R,col=group.x*T,h=group.z;
    means+=h*D;
    auto q=tensor(means+row*3*W,dextents<int,2>{{D,R}},array<int,2>{{1,3*W}});
    auto k=tensor(means+col*3*W+W,dextents<int,2>{{D,T}},array<int,2>{{1,3*W}});
    auto dest=tensor(map+(h*B+row)*M+col,dextents<int,2>{{T,R}},array<int,2>{{1,M}});
    constexpr auto dot=matmul2d_descriptor(R,T,D,false,true,false);
    matmul2d<dot,execution_simdgroup> qk;
    qk.run(q,k,dest);
}}"#,
        a.dim,
        a.heads * a.dim,
        a.blocks(),
        a.map_stride()
    );
    Ok(Shader { source, grid: Some([a.blocks() / 32, a.blocks() / BLOCK, a.heads]), threads: 128 })
}

/// Walk each selected block in two 32-key tiles, then visit the other
/// blocks' means once. A mean represents as many keys as its block holds.
pub(super) fn sparse_attention(a: Sparse) -> Result<Shader> {
    ensure!(a.elem == Elem::Bf16, "unsupported Metal sparse attention {a:?}");
    let source = format!(
        r#"{HEADER}
kernel void compute(device bfloat* input [[buffer(0)]],device bfloat* means [[buffer(1)]],
    device uint* map [[buffer(2)]],device uint* counts [[buffer(3)]],device bfloat* out [[buffer(4)]],
    uint simd [[simdgroup_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]){{
    constexpr int R=16,T=32,D={},PART=D,QS={},KS=QS,OS={},W={},B={},M={},rows=R;
    constexpr float SCALE={}f;
    uint end=min(counts[0],{}u), h=group.y, qs=group.x*{BLOCK}+simd*R;
    if(qs>=end)return;
    input+=h*D;
    means+=h*D;
    out+=qs*OS+h*D;
    map+=(h*B+group.x)*M;
    device bfloat *q=input+qs*QS+{}, *k=input+{}, *v=input+{};
{ONLINE_START}
    threadgroup bfloat scratch[R*T*4]; threadgroup bfloat* tile=scratch+R*T*simd;
    uint kept=map[B], block=map[B+1], blocks=(end+{BLOCK}-1)/{BLOCK};
    for(uint step=0;step<2*kept+(blocks+T-1)/T;step++){{
        bool pooled=step>=2*kept;
        uint base=pooled?(step-2*kept)*T:block*{BLOCK}+(step%2)*T;
        if(!pooled && step%2==1)block=map[block]-1;
        if(!pooled && base>=end)continue;
        int stride=pooled?3*W:KS;
        auto key=tensor((pooled?means+W:k)+base*stride,dextents<int,2>{{D,T}},array<int,2>{{1,stride}});
        auto val=tensor((pooled?means+2*W:v)+base*stride,dextents<int,2>{{D,T}},array<int,2>{{1,stride}});
        auto scores=qk.get_destination_cooperative_tensor<decltype(query),decltype(key),float>();
        qk.run(query,key,scores);
        for(ushort i=0;i<scores.get_capacity();i++){{
            auto pos=scores.get_multidimensional_index(i);
            uint col=base+pos[0];
            float score=scores[i]*SCALE;
            if(pooled){{
                uint n=min({BLOCK}u,end-col*{BLOCK});
                scores[i]=col<blocks && map[col]==0?score+log(float(n)):-1.e30f;
            }}else scores[i]=col<end?score:-1.e30f;
        }}
{ONLINE_UPDATE}
    }}
    for(auto it=result.begin();it!=result.end();it++)*it/=*sum.map_iterator(it);
    for(ushort i=0;i<result.get_capacity();i++){{
        auto pos=result.get_multidimensional_index(i);
        out[pos[1]*OS+pos[0]]=bfloat(result[i]);
    }}
}}"#,
        a.dim,
        a.stride,
        a.out_stride,
        a.heads * a.dim,
        a.blocks(),
        a.map_stride(),
        format_args!("{:.10}", a.scale),
        a.tokens,
        a.q_at,
        a.k_at,
        a.v_at
    );
    Ok(Shader { source, grid: Some(a.attend_groups()), threads: 128 })
}

/// Attention inside windows (`diffuse_spirv::window`). A SIMD group owns the
/// queries of a group's four frames at 2 by 2 places, one head. It reads each
/// key frame its queries see a row of the windows' union at a time; a query
/// gives the keys outside its own window no weight.
pub(super) fn window(w: Window) -> Result<Shader> {
    let dim = diffuse_spirv::window::DIM;
    ensure!(w.kv_stride.is_multiple_of(16) && w.kw < 16 && w.kh < 32, "unsupported Metal window attention {w:?}");
    let (kh, kw) = if w.shifted { (w.kh.min(w.rows), w.kw.min(w.cols)) } else { (w.kh, w.kw) };
    let (shifts, lowered) = match w.shifts {
        true => (", device float* shifts [[buffer(4)]]", "low[i]=shifts[token*HEADS+head];"),
        false => ("", ""),
    };
    // The plan pads the keys by 16. Use a whole tensor tile even for a
    // 12-key union and mask the columns beyond each query's window.
    let run = 16;
    let start = if w.shifted { "clamp(at-full/2,0,len-k)" } else { "at-full/2" };
    let source = format!(
        r#"{HEADER}
static inline int first(int at,int full,int k,int len){{ return {start}; }}
kernel void compute(device bfloat* q [[buffer(0)]],device bfloat* kv [[buffer(1)]],
    device uint* table [[buffer(2)]],device bfloat* out [[buffer(3)]]{shifts},
    uint3 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){{
    constexpr int R=16,D={dim},T={run},KH={kh},KW={kw},ROWS={},COLS={},HEADS={};
    constexpr int QS={},KS={},OS={};
    uint head=group.z%HEADS;
    device uint* row=table+group.z/HEADS*{};
    int X=group.x*2,Y=group.y*2;
    int top[2],left[2];
    for(int i=0;i<2;i++){{
        top[i]=first(min(Y+i,ROWS-1),{},KH,ROWS);
        left[i]=first(min(X+i,COLS-1),{},KW,COLS);
    }}
    int y0=max(top[0],0),x0=max(left[0],0);
    int y1=min(top[1]+KH,ROWS);
    threadgroup bfloat held[R*D]; threadgroup bfloat weights[R*T];
    bool wanted[R]; uint place[R]; float low[R],total[R];
    for(int i=0;i<R;i++){{
        int y=Y+i/2%2,x=X+i%2;
        uint from=row[i/4],to=row[4+i/4];
        wanted[i]=from!={NONE}u&&y<ROWS&&x<COLS;
        uint cell=min(y,ROWS-1)*COLS+min(x,COLS-1);
        uint token=(wanted[i]?from:0)*ROWS*COLS+cell;
        place[i]=((wanted[i]?to:0)*ROWS*COLS+cell)*OS+head*D+{};
        low[i]=0;total[i]=0;{lowered}
        for(uint d=lane;d<uint(D);d+=32)held[i*D+d]=q[token*QS+head*D+{}+d];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr auto dot=matmul2d_descriptor(R,T,D,false,true,false);
    constexpr auto weighted=matmul2d_descriptor(R,D,T,false,false,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dot,execution_simdgroup> qk;
    matmul2d<weighted,execution_simdgroup> pv;
    auto query=tensor(held,dextents<int,2>{{D,R}});
    auto p=tensor(weights,dextents<int,2>{{T,R}});
    auto like=tensor(kv,dextents<int,2>{{D,T}},array<int,2>{{1,KS}});
    auto result=pv.get_destination_cooperative_tensor<decltype(p),decltype(like),float>();
    for(ushort i=0;i<result.get_capacity();i++)result[i]=0;
    uint frames=row[8];
    for(uint e=0;e<frames;e++){{
        uint frame=row[{HEAD}+2*e],seen=row[{HEAD}+2*e+1];
        for(int y=y0;y<y1;y++){{
            device bfloat* at=kv+((frame*ROWS+y)*COLS+x0)*KS+head*D;
            auto key=tensor(at+{},dextents<int,2>{{D,T}},array<int,2>{{1,KS}});
            auto val=tensor(at+{},dextents<int,2>{{D,T}},array<int,2>{{1,KS}});
            auto scores=qk.get_destination_cooperative_tensor<decltype(query),decltype(key),float>();
            qk.run(query,key,scores);
            for(ushort n=0;n<scores.get_capacity();n++){{
                auto pos=scores.get_multidimensional_index(n);
                int i=pos[1],x=x0+int(pos[0]),t=top[i/2%2],l=left[i%2];
                bool sees=(seen>>(i/4)&1)!=0&&y>=t&&y<t+KH&&x>=l&&x<l+KW&&x<COLS;
                float weight=sees?exp2(scores[n]-low[i]):0.f;
                total[i]+=weight;
                weights[i*T+pos[0]]=bfloat(weight);
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);
            pv.run(p,val,result);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }}
    }}
    for(int i=0;i<R;i++)total[i]=max(simd_sum(total[i]),1.1754944e-38f);
    for(ushort n=0;n<result.get_capacity();n++){{
        auto pos=result.get_multidimensional_index(n);
        if(wanted[pos[1]])out[place[pos[1]]+pos[0]]=bfloat(result[n]/total[pos[1]]);
    }}
}}"#,
        w.rows,
        w.cols,
        w.heads,
        w.q_stride,
        w.kv_stride,
        w.out_stride,
        w.row(),
        w.kh,
        w.kw,
        w.out_at,
        w.q_at,
        w.k_at,
        w.v_at,
        NONE = diffuse_spirv::window::NONE,
        HEAD = diffuse_spirv::window::HEAD,
    );
    Ok(Shader { source, grid: Some([w.cols.div_ceil(2), w.rows.div_ceil(2), w.groups * w.heads]), threads: 32 })
}

/// One group per 8 x 8 cell, one SIMD group per two rows of queries.
/// Walk just the cells touched by those two rows. Clamp each query's
/// window separately, including at the edges of a partially filled cell.
pub(super) fn nearby(a: Nearby) -> Result<Shader> {
    ensure!(a.elem == Elem::Bf16 && a.dim.is_multiple_of(16), "unsupported Metal neighbourhood {a:?}");
    let source = format!(
        r#"{HEADER}
kernel void compute(device bfloat* q [[buffer(0)]],device bfloat* k [[buffer(1)]],
    device bfloat* v [[buffer(2)]],device bfloat* out [[buffer(3)]],
    uint simd [[simdgroup_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]){{
    constexpr int C={CELL},T=C*C,R=16,D={},S={},OS={},COLS={},W={};
    constexpr int2 last=int2({},{})-W;
    constexpr float scale={}f, shift={}f;
    int2 origin=int2(group.x%COLS,group.x/COLS)*C+int2(0,simd*R/C);
    int2 first=clamp(origin-W/2,int2(0),last)/C;
    int2 finalCell=(clamp(origin+int2(C-1,R/C-1)-W/2,int2(0),last)+W-1)/C;
    uint h=group.y*D, qs=group.x*T+simd*R;
    q+=qs*S+h+{};
    k+=h+{};
    v+=h+{};
    out+=qs*OS+h;
    constexpr auto dot=matmul2d_descriptor(R,T,D,false,true,false);
    constexpr auto weighted=matmul2d_descriptor(R,D,T,false,false,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dot,execution_simdgroup> qk;
    matmul2d<weighted,execution_simdgroup> pv;
    auto query=tensor(q,dextents<int,2>{{D,R}},array<int,2>{{1,S}});
    auto result=pv.get_destination_cooperative_tensor<decltype(query),decltype(query),float>();
    auto sum=qk.get_row_reduction_destination_cooperative_tensor<decltype(query),decltype(query),float>();
    for(ushort i=0;i<sum.get_capacity();i++)sum[i]=0;
    for(ushort i=0;i<result.get_capacity();i++)result[i]=0;
    threadgroup bfloat scratch[T*T]; threadgroup bfloat* tile=scratch+R*T*simd;
    for(int y=first.y;y<=finalCell.y;y++)for(int x=first.x;x<=finalCell.x;x++){{
        uint base=(y*COLS+x)*T*S;
        auto key=tensor(k+base,dextents<int,2>{{D,T}},array<int,2>{{1,S}});
        auto val=tensor(v+base,dextents<int,2>{{D,T}},array<int,2>{{1,S}});
        auto scores=qk.get_destination_cooperative_tensor<decltype(query),decltype(key),float>();
        qk.run(query,key,scores);
        for(ushort i=0;i<scores.get_capacity();i++){{
            auto pos=scores.get_multidimensional_index(i);
            int2 start=clamp(origin+int2(pos[1]%C,pos[1]/C)-W/2,int2(0),last);
            int2 pixel=int2(x,y)*C+int2(pos[0]%C,pos[0]/C);
            bfloat w=all(uint2(pixel-start)<uint(W))?bfloat(exp(scores[i]*scale-shift)):bfloat(0);
            scores[i]=float(w);
            tile[pos[1]*T+pos[0]]=w;
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto part=qk.get_row_reduction_destination_cooperative_tensor<decltype(query),decltype(query),float>();
        reduce_rows(scores,part);
        for(ushort i=0;i<sum.get_capacity();i++)sum[i]+=part[i];
        auto p=tensor(tile,dextents<int,2>{{T,R}});
        pv.run(p,val,result);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }}
    for(auto it=result.begin();it!=result.end();it++)*it/=*sum.map_iterator(it);
    for(ushort i=0;i<result.get_capacity();i++){{
        auto pos=result.get_multidimensional_index(i);
        out[pos[1]*OS+pos[0]]=bfloat(result[i]);
    }}
}}"#,
        a.dim,
        a.stride,
        a.out_stride,
        a.cells_held()[1],
        a.window,
        a.across,
        a.down,
        format_args!("{:.10}", a.scale),
        format_args!("{:.10}", a.shift),
        a.q_at,
        a.k_at,
        a.v_at
    );
    Ok(Shader { source, grid: Some([a.tokens() / (CELL * CELL), a.heads, 1]), threads: 128 })
}

/// Stage the very long rows of Gemma's concatenated states in compact
/// tiles. Direct tensor loads at a stride of 188160 produced incorrect
/// offsets on the M5. Four SIMD groups share a 64 by 64 result tile.
fn wide(g: Gemm) -> Result<Shader> {
    ensure!(
        g.a == Elem::Bf16
            && g.out == Elem::Bf16
            && g.m.is_multiple_of(64)
            && g.n.is_multiple_of(64)
            && g.k.is_multiple_of(64)
            && g.scales
            && g.bias
            && g.plus.is_none()
            && g.conv.is_none()
            && g.w_at == 0
            && g.out_at == 0
            && g.out_stride == 0
            && !g.gelu
            && !g.silu
            && g.pair == 0,
        "unsupported wide Metal projection {g:?}"
    );
    let source = format!(
        r#"{HEADER}
kernel void compute(device bfloat* x [[buffer(0)]],device bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],device bfloat* bias [[buffer(3)]],device float* scale [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]){{
    constexpr int K={}, N={};
    uint row=group.y*64,col=group.x*64,m=lane/64*32,n=lane/32%2*32;
    threadgroup bfloat a[4096],b[4096];
    auto left=tensor(a+m*64,dextents<int,2>{{64,32}});
    auto right=tensor(b+n*64,dextents<int,2>{{64,32}});
    constexpr auto desc=matmul2d_descriptor(32,32,64,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroup> op;
    auto acc=op.get_destination_cooperative_tensor<decltype(left),decltype(right),float>();
    for(ushort i=0;i<acc.get_capacity();i++)acc[i]=0;
    for(uint j=0;j<K;j+=64){{
        for(uint i=lane;i<4096/4;i+=128){{
            ((threadgroup bfloat4*)a)[i]=*((device bfloat4*)(x+(row+i/16)*K+j+(i%16)*4));
            ((threadgroup bfloat4*)b)[i]=*((device bfloat4*)(w+(col+i/16)*K+j+(i%16)*4));
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(left,right,acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    for(ushort i=0;i<acc.get_capacity();i++){{
        auto pos=acc.get_multidimensional_index(i);
        uint c=col+n+pos[0];
        y[(row+m+pos[1])*N+c]=bfloat(acc[i]*scale[c]+float(bias[c]));
    }}
}}"#,
        g.k, g.n
    );
    Ok(Shader { source, grid: Some([g.n / 64, g.m / 64, 1]), threads: 128 })
}
