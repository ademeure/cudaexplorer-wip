//! The model's input: one warp's scheduled instructions with control words and
//! per-opcode pipe and latency already resolved by Python.

use serde::Deserialize;

/// One scheduled instruction.
#[derive(Clone, Debug, Deserialize)]
pub struct Inst {
    /// nvdisasm-style text for labels.
    #[serde(default)]
    pub text: String,
    /// Opcode root ("FFMA", "LDG").
    #[serde(default)]
    pub root: String,
    /// Execution pipe ("fma", "fp64", "alu", "uniform", "lsu", "tensor").
    pub pipe: String,
    /// Result latency in cycles.
    pub latency: u64,
    /// Cycles on its pipe (≈ 1 / peak per cycle, >= 1).
    #[serde(default = "one")]
    pub throughput: u64,
    /// Stall field: cycles before the next instruction issues.
    pub stall: u64,
    /// Yield bit (1 = keep issuing).
    #[serde(default)]
    pub yield_bit: u8,
    /// Source registers read (for RF read-port pressure).
    #[serde(default)]
    pub reads: Vec<String>,
    /// Destination registers written (for RF write-port pressure).
    #[serde(default)]
    pub writes: Vec<String>,
    /// Sources served by the reuse cache (NVIDIA's bits 122-125): no RF port.
    #[serde(default)]
    pub reuse: Vec<String>,
    /// Write barrier (0-5, 7 = none).
    #[serde(default = "nobar")]
    pub wrtdb: u8,
    /// Read barrier (0-5, 7 = none).
    #[serde(default = "nobar")]
    pub readb: u8,
    /// 6-bit wait mask.
    #[serde(default)]
    pub watdb: u8,
    /// Observed load latency from a silicon trace, used verbatim (M8 replay);
    /// `None` models the hierarchy.
    #[serde(default)]
    pub mem_latency: Option<u64>,
    /// Branch target index, taken with `branch_taken_rate` (seeded); backward is a
    /// loop. `None` = straight line.
    #[serde(default)]
    pub branch_target: Option<usize>,
    /// Unpredicated branch: always taken.
    #[serde(default)]
    pub branch_uncond: bool,
    /// Phase-1 reason-ledger summary for the tooltip (`dump_schedule --reasons`).
    #[serde(default)]
    pub reason: String,
}

fn one() -> u64 {
    1
}
fn nobar() -> u8 {
    7
}

impl Inst {
    /// RF read ports needed: sources minus reuse-cached ones.
    pub fn read_ports(&self) -> usize {
        self.reads.iter().filter(|r| !self.reuse.contains(r)).count()
    }
    pub fn is_load(&self) -> bool {
        self.pipe == "lsu" && self.wrtdb != 7
    }
}

/// A whole scheduled warp.
#[derive(Clone, Debug, Deserialize)]
pub struct Program {
    #[serde(default)]
    pub arch: String,
    #[serde(default)]
    pub name: String,
    pub insts: Vec<Inst>,
}

impl Program {
    pub fn from_json(s: &str) -> anyhow::Result<Self> {
        Ok(serde_json::from_str(s)?)
    }

    /// A captured multi-warp trace `{"warps": [...]}` for M8 replay; `None` for a
    /// single-warp program.
    pub fn warps_from_json(s: &str) -> Option<Vec<Program>> {
        #[derive(Deserialize)]
        struct WarpTrace {
            warps: Vec<Program>,
        }
        serde_json::from_str::<WarpTrace>(s).ok().map(|t| t.warps)
    }
}
