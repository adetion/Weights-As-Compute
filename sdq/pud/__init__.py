"""PUD-MODEL tier: analytic model, simulators, error model, RTL reference.

All numbers produced here are MODEL OUTPUTS from the parameter blocks in
sdq.pud.model.PudParams / sim.SimConfig / stream.StreamParams. They are not
silicon measurements and make no claim about any vendor DRAM. See
docs/PUD_SPEC.md for the interface contract.

Stage 2 adds a command-level DDR4/PIM simulator (dram, dram_energy, calib,
workload, bitplane, mxfp4_mech) whose output is labeled SIMULATED. See
docs/PUD_SIM.md and docs/TOP_VENUE_RESULTS.md.
"""
