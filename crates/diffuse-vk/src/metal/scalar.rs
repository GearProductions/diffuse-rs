//! Lower only the straight-line arithmetic, reductions and structured control
//! flow emitted by Kb. This is deliberately not a general SPIR-V reader.
use super::Shader;
use anyhow::{Result, bail, ensure};
use diffuse_spirv::Kernel;
use rspirv::{
    dr::load_words,
    spirv::{BuiltIn, Decoration, Op::*},
};
use std::fmt::Write;

pub(super) fn translate(k: &Kernel) -> Result<Shader> {
    ensure!(!k.words.is_empty() && !k.needs.coop, "no Metal implementation for this matrix or PTX-only kernel");
    let m = load_words(&k.words).map_err(|e| anyhow::anyhow!("internal SPIR-V: {e:?}"))?;
    ensure!(m.functions.len() == 1, "unexpected helper in scalar kernel");
    let len = m.header.as_ref().unwrap().bound as usize;
    let mut names: Vec<_> = (0..len).map(|id| format!("v{id}")).collect();
    let mut bindings = vec![None; len];
    let mut source = std::string::String::from(
        "#include <metal_stdlib>\nusing namespace metal;\nkernel void compute(uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]",
    );
    for i in &m.annotations {
        if i.class.opcode != Decorate {
            continue;
        }
        let a = &i.operands;
        let id = a[0].unwrap_id_ref() as usize;
        match a[1].unwrap_decoration() {
            Decoration::Binding => bindings[id] = Some(a[2].unwrap_literal_bit32()),
            Decoration::BuiltIn => {
                names[id] = match a[2].unwrap_built_in() {
                    BuiltIn::WorkgroupId => "group",
                    BuiltIn::LocalInvocationIndex => "lane",
                    other => bail!("unsupported Metal input {other:?}"),
                }
                .into()
            }
            _ => {}
        }
    }
    for i in &m.types_global_values {
        let id = i.result_id.unwrap() as usize;
        let a = &i.operands;
        let ty = || names[i.result_type.unwrap() as usize].as_str();
        names[id] = match i.class.opcode {
            TypeBool => "bool".into(),
            TypeInt => match (a[0].unwrap_literal_bit32(), a[1].unwrap_literal_bit32()) {
                (32, 0) => "uint",
                (32, 1) => "int",
                (8, 1) => "char",
                _ => bail!("unsupported integer"),
            }
            .into(),
            TypeFloat => match a[0].unwrap_literal_bit32() {
                32 => "float",
                16 if a.len() > 1 => "bfloat",
                16 => "half",
                _ => bail!("unsupported float"),
            }
            .into(),
            TypeVector => format!("{}{}", names[a[0].unwrap_id_ref() as usize], a[1].unwrap_literal_bit32()),
            TypeStruct | TypePointer | TypeRuntimeArray => names[a.last().unwrap().unwrap_id_ref() as usize].clone(),
            Constant => {
                let b = a[0].unwrap_literal_bit32();
                if ty() == "float" { format!("as_type<float>({b}u)") } else { format!("{b}u") }
            }
            SpecConstantTrue | ConstantTrue => "true".into(),
            ConstantFalse => "false".into(),
            Variable => {
                if let Some(slot) = bindings[id] {
                    write!(source, ", device {}* v{id} [[buffer({slot})]]", ty())?;
                }
                continue;
            }
            TypeVoid | TypeFunction => continue,
            op => bail!("unsupported scalar declaration {op:?}"),
        };
    }
    source.push_str("){\n");
    // Kb emits blocks in lexical order. if_ and return_if have one arm.
    // for_range has a header, condition, body, increment and back edge.
    let mut closes = Vec::new();
    let mut loop_test = false;
    for block in &m.functions[0].blocks {
        let label = block.label.as_ref().unwrap().result_id.unwrap();
        while closes.last() == Some(&label) {
            closes.pop();
            source.push_str("}\n");
        }
        for i in &block.instructions {
            let a = &i.operands;
            let v = |index: usize| names[a[index].unwrap_id_ref() as usize].as_str();
            let id = i.result_id.unwrap_or(0) as usize;
            let ty = || names[i.result_type.unwrap() as usize].as_str();
            let op = i.class.opcode;
            let binary = |s: &str| format!("{} {s} {}", v(0), v(1));
            let expr = match op {
                Variable => {
                    writeln!(source, "{} v{id};", ty())?;
                    continue;
                }
                AccessChain => {
                    names[id] = format!("{}[{}]", v(0), v(2));
                    continue;
                }
                Load => v(0).into(),
                Store => {
                    writeln!(source, "{} = {};", v(0), v(1))?;
                    continue;
                }
                CompositeExtract => format!("{}[{}]", v(0), a[1].unwrap_literal_bit32()),
                CompositeConstruct => format!("{}({})", ty(), (0..a.len()).map(v).collect::<Vec<_>>().join(",")),
                Bitcast => format!("as_type<{}>({})", ty(), v(0)),
                FConvert | ConvertUToF | ConvertSToF | ConvertFToU => format!("{}({})", ty(), v(0)),
                FAdd | IAdd => binary("+"),
                FSub | ISub => binary("-"),
                FMul | IMul => binary("*"),
                FDiv | UDiv => binary("/"),
                UMod => binary("%"),
                ULessThan | FOrdLessThan => binary("<"),
                UGreaterThan | FOrdGreaterThan => binary(">"),
                UGreaterThanEqual => binary(">="),
                IEqual => binary("=="),
                INotEqual => binary("!="),
                LogicalAnd => binary("&&"),
                LogicalOr => binary("||"),
                BitwiseAnd => binary("&"),
                BitwiseOr => binary("|"),
                BitwiseXor => binary("^"),
                ShiftLeftLogical => binary("<<"),
                ShiftRightLogical => binary(">>"),
                LogicalNot => format!("!{}", v(0)),
                IsNan => format!("isnan({})", v(0)),
                Select => format!("{} ? {} : {}", v(0), v(1), v(2)),
                GroupNonUniformFAdd => format!("simd_sum({})", v(2)),
                GroupNonUniformFMax => format!("simd_max({})", v(2)),
                GroupNonUniformShuffleXor => format!("simd_shuffle_xor({}, ushort({}))", v(1), v(2)),
                GroupNonUniformShuffle => format!("simd_shuffle({}, ushort({}))", v(1), v(2)),
                ExtInst => {
                    let f = match a[1].unwrap_literal_ext_inst_integer() {
                        2 => "rint",
                        4 => "abs",
                        6 => "sign",
                        13 => "sin",
                        14 => "cos",
                        27 => "exp",
                        28 => "log",
                        29 => "exp2",
                        31 => "sqrt",
                        32 => "rsqrt",
                        37 | 38 => "min",
                        40 => "max",
                        n => bail!("unsupported scalar function {n}"),
                    };
                    format!("{f}({})", (2..a.len()).map(v).collect::<Vec<_>>().join(","))
                }
                Branch | SelectionMerge => continue,
                LoopMerge => {
                    closes.push(a[0].unwrap_id_ref());
                    source.push_str("while(true){\n");
                    loop_test = true;
                    continue;
                }
                BranchConditional => {
                    if loop_test {
                        writeln!(source, "if (!{}) break;", v(0))?;
                        loop_test = false;
                    } else {
                        closes.push(a[2].unwrap_id_ref());
                        writeln!(source, "if ({}) {{", v(0))?;
                    }
                    continue;
                }
                Return => {
                    source.push_str("return;\n");
                    continue;
                }
                _ => bail!("unsupported Metal scalar instruction {op:?}"),
            };
            writeln!(source, "{} v{id} = {expr};", ty())?;
        }
    }
    ensure!(closes.is_empty(), "unbalanced Metal control flow");
    source.push('}');
    Ok(Shader { source, grid: None, threads: k.needs.threads })
}
