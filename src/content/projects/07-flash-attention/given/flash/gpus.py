"""Rough specifications of three data-centre GPUs, for back-of-the-envelope models.

flops      peak dense fp16 or bf16 tensor-core rate, in operations per second (real kernels reach a fraction)
bandwidth  HBM (or, for the T4, GDDR6) bandwidth in bytes per second
sms        streaming multiprocessors: how many blocks of work run at once, at one block per SM
sram       shared memory per SM, in bytes: the on-chip space for one block's tiles
launch     a typical kernel launch overhead, in seconds
"""
GPUS = {
    'T4': {'flops': 65e12, 'bandwidth': 320e9, 'sms': 40, 'sram': 64 * 1024, 'launch': 5e-6},
    'A100': {'flops': 312e12, 'bandwidth': 1.555e12, 'sms': 108, 'sram': 164 * 1024, 'launch': 5e-6},
    'H100': {'flops': 989e12, 'bandwidth': 3.35e12, 'sms': 132, 'sram': 228 * 1024, 'launch': 5e-6},
}
