//! A model at a size, laid out before anything runs: its buffers, its kernels (each kept once), and the calls
//! in order. Nothing here touches a device; `diffuse-vk` loads a plan and runs it.

use crate::Kernel;

/// What a buffer is to the plan's user.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Read from a weight file: the buffer's name is the tensor's.
    Weight,
    /// Given before a run.
    Input,
    /// Written and read by the kernels on the way.
    Scratch,
    /// The result.
    Output,
}

/// A buffer of the plan.
#[derive(Clone, Debug)]
pub struct Space {
    pub name: String,
    pub bytes: u64,
    pub kind: Kind,
    /// For weights made of several of the file's tensors one after another (two layers a kernel reads as one):
    /// their names in order. Empty for a buffer that is one tensor, its own name's.
    pub parts: Vec<String>,
    /// Not 0: the parts lie side by side instead, and each is this many rows: a row of the buffer is that row of
    /// every part in turn (two layers of the same outputs read as one layer of both their inputs).
    pub rows: u32,
}

impl Space {
    /// The tensors a weight buffer is filled with, in order.
    pub fn tensors(&self) -> Vec<&str> {
        if self.parts.is_empty() { vec![self.name.as_str()] } else { self.parts.iter().map(String::as_str).collect() }
    }
}

/// One kernel run: which kernel, its workgroups, and for each buffer it binds, which buffer and from which byte.
#[derive(Clone, Debug)]
pub struct Call {
    pub label: String,
    pub kernel: usize,
    pub groups: [u32; 3],
    pub binds: Vec<(usize, u64)>,
    /// The operations of its products (two a multiply-add), for a rate; 0 for a kernel that multiplies nothing.
    pub flops: f64,
    /// Whether the next call may run at the same time (`Plan::beside`).
    pub beside: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Plan {
    pub buffers: Vec<Space>,
    pub kernels: Vec<Kernel>,
    pub calls: Vec<Call>,
    /// Buffers whose bytes from a place on start as zeros (the buffer, the first byte): see `zeros_from`.
    pub zeros: Vec<(usize, u64)>,
}

impl Plan {
    pub fn new() -> Plan {
        Plan::default()
    }

    /// The buffer of that name, added if it is new. Asked for again, it must be the same size and kind.
    pub fn buffer(&mut self, name: &str, bytes: u64, kind: Kind) -> usize {
        if let Some(i) = self.buffers.iter().position(|b| b.name == name) {
            assert!(self.buffers[i].bytes == bytes && self.buffers[i].kind == kind, "{name} was laid out differently before");
            return i;
        }
        self.buffers.push(Space { name: name.to_string(), bytes, kind, parts: Vec::new(), rows: 0 });
        self.buffers.len() - 1
    }

    /// The weight buffer of that name, made the first time it is asked for.
    pub fn weight(&mut self, name: &str, bytes: u64) -> usize {
        self.buffer(name, bytes, Kind::Weight)
    }

    /// A weight buffer made of several tensors of the file, one after another.
    pub fn weights(&mut self, name: &str, parts: &[String], bytes: u64) -> usize {
        let i = self.buffer(name, bytes, Kind::Weight);
        self.buffers[i].parts = parts.to_vec();
        i
    }

    /// A weight buffer made of several tensors of the file side by side, each of `rows` rows.
    pub fn weights_beside(&mut self, name: &str, parts: &[String], bytes: u64, rows: u32) -> usize {
        let i = self.weights(name, parts, bytes);
        self.buffers[i].rows = rows;
        i
    }

    /// The buffer's bytes from `at` (a multiple of 4) to its end start as zeros: rows a kernel reads and none
    /// writes, which must hold numbers (an attention's last blocks of keys). A buffer's memory otherwise comes
    /// holding whatever was there.
    pub fn zeros_from(&mut self, buffer: usize, at: u64) {
        assert!(at.is_multiple_of(4) && at <= self.buffers[buffer].bytes, "zeros start at a multiple of 4 bytes inside the buffer");
        if at < self.buffers[buffer].bytes {
            self.zeros.push((buffer, at));
        }
    }

    /// The buffer of that name.
    pub fn find(&self, name: &str) -> Option<usize> {
        self.buffers.iter().position(|b| b.name == name)
    }

    /// Adds a call. A kernel already in the plan (the same module) is not kept twice: a model's blocks share theirs.
    pub fn call(&mut self, label: impl Into<String>, kernel: Kernel, groups: [u32; 3], binds: &[(usize, u64)], flops: f64) {
        assert_eq!(kernel.buffers as usize, binds.len(), "a kernel binds as many buffers as it declares");
        for (b, at) in binds {
            assert!(*at < self.buffers[*b].bytes, "a binding starts past the end of {}", self.buffers[*b].name);
        }
        let kernel = match self.kernels.iter().position(|k| k.words == kernel.words && k.ptx == kernel.ptx) {
            Some(i) => i,
            None => {
                self.kernels.push(kernel);
                self.kernels.len() - 1
            }
        };
        self.calls.push(Call { label: label.into(), kernel, groups, binds: binds.to_vec(), flops, beside: false });
    }

    /// Lets the next call run at the same time as the last one: neither writes what the other reads or writes. A short
    /// call then fills the card's units that a long one leaves idle at its end. (A device may still run one after the other.)
    pub fn beside(&mut self) {
        self.calls.last_mut().expect("a call to run beside").beside = true;
    }

    /// Runs the calls `first`, and the calls right after them up to `end`, at the same time: a group of either (calls that
    /// run beside each other) with one of the other's, in order. No call of one may write what one of the other reads or
    /// writes.
    pub fn alongside(&mut self, first: std::ops::Range<usize>, end: usize) {
        let groups = |calls: Vec<Call>| -> Vec<Vec<Call>> {
            let mut groups = vec![Vec::new()];
            for call in calls {
                let ends = !call.beside;
                groups.last_mut().expect("a group").push(call);
                if ends {
                    groups.push(Vec::new());
                }
            }
            groups.retain(|g| !g.is_empty());
            groups
        };
        let after = self.calls.split_off(end);
        let second = groups(self.calls.split_off(first.end));
        let first = groups(self.calls.split_off(first.start));
        let (mut a, mut b) = (first.into_iter(), second.into_iter());
        loop {
            let mut group: Vec<Call> = a.next().into_iter().chain(b.next()).flatten().collect();
            let Some(last) = group.len().checked_sub(1) else { break };
            group.iter_mut().enumerate().for_each(|(i, call)| call.beside = i < last);
            self.calls.append(&mut group);
        }
        self.calls.extend(after);
    }

    /// The operations of all the calls' products.
    pub fn flops(&self) -> f64 {
        self.calls.iter().map(|c| c.flops).sum()
    }

    /// The bytes of the buffers of a kind.
    pub fn bytes(&self, kind: Kind) -> u64 {
        self.buffers.iter().filter(|b| b.kind == kind).map(|b| b.bytes).sum()
    }

    /// The calls `calls` alone, as a plan of their own: the buffers they bind (names, sizes, kinds and parts kept, in
    /// the order the calls first bind them), their kernels, the zeros of those buffers. For a model run in parts on
    /// a card that cannot hold it whole: what one part writes and a later part reads is its user's to carry.
    pub fn part(&self, calls: std::ops::Range<usize>) -> Plan {
        let mut part = Plan::new();
        let (mut buffers, mut kernels) = (vec![None; self.buffers.len()], vec![None; self.kernels.len()]);
        for call in &self.calls[calls] {
            let kernel = *kernels[call.kernel].get_or_insert_with(|| {
                part.kernels.push(self.kernels[call.kernel].clone());
                part.kernels.len() - 1
            });
            let binds = call
                .binds
                .iter()
                .map(|&(b, at)| {
                    let b = *buffers[b].get_or_insert_with(|| {
                        part.buffers.push(self.buffers[b].clone());
                        part.buffers.len() - 1
                    });
                    (b, at)
                })
                .collect();
            part.calls.push(Call { label: call.label.clone(), kernel, groups: call.groups, binds, flops: call.flops, beside: false });
        }
        part.zeros = self.zeros.iter().filter_map(|&(b, at)| buffers[b].map(|b| (b, at))).collect();
        part
    }

    /// The buffers the calls `calls` bind, by their index in this plan.
    pub fn bound(&self, calls: std::ops::Range<usize>) -> Vec<usize> {
        let mut bound: Vec<usize> = self.calls[calls].iter().flat_map(|c| c.binds.iter().map(|b| b.0)).collect();
        bound.sort_unstable();
        bound.dedup();
        bound
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Elem;
    use crate::rows::Add;

    #[test]
    fn a_part_of_a_plan_binds_its_own_buffers_and_kernels() {
        let mut plan = Plan::new();
        let names = ["w0", "w1", "x", "y"];
        let [w0, w1, x, y] = names.map(|n| plan.buffer(n, 1024, if n.starts_with('w') { Kind::Weight } else { Kind::Scratch }));
        plan.zeros_from(y, 512);
        let add = Add { tokens: 4, width: 128, elem: Elem::Bf16 }.kernel();
        plan.call("first", add.clone(), [1, 1, 1], &[(w0, 0), (x, 0), (x, 0)], 0.0);
        plan.call("second", add, [1, 1, 1], &[(w1, 0), (x, 0), (y, 0)], 0.0);
        let second = plan.part(1..2);
        assert_eq!(second.buffers.iter().map(|b| b.name.as_str()).collect::<Vec<_>>(), ["w1", "x", "y"]);
        assert_eq!((second.kernels.len(), second.calls[0].binds.clone(), second.zeros.clone()), (1, vec![(0, 0), (1, 0), (2, 0)], vec![(2, 512)]));
        assert_eq!((plan.part(0..1).zeros.len(), plan.bound(0..2)), (0, vec![w0, w1, x, y]));
    }

    #[test]
    fn a_kernel_called_twice_is_kept_once() {
        let mut plan = Plan::new();
        let (a, b) = (plan.buffer("a", 1024, Kind::Input), plan.buffer("b", 1024, Kind::Scratch));
        assert_eq!(plan.buffer("a", 1024, Kind::Input), a);
        let add = Add { tokens: 4, width: 128, elem: Elem::Bf16 };
        plan.call("first", add.kernel(), add.groups(), &[(a, 0), (a, 0), (b, 0)], 0.0);
        plan.call("second", add.kernel(), add.groups(), &[(b, 0), (a, 0), (b, 512)], 0.0);
        assert_eq!((plan.kernels.len(), plan.calls.len(), plan.bytes(Kind::Scratch)), (1, 2, 1024));
    }
}
