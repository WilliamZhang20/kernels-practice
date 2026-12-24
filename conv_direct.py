# Inspired by CS229s @ Stanford from fall 2023 w/ Azalia Mirhoseini and Simran Arora

def conv_direct(x: torch.Tensor, h: torch.Tensor):
    seqlen = x.shape[-1]
    y = torch.zeros_like(x)

    # Nested loop => still quadratic in time domain to compute!!
    for i in range(seqlen):
        values = [i - l for l in range(len(h))]
        res = 0
        for j, value in range(enumerate(values)):
            if value >= 0 and value < seqlen:
                res += x[value] * h[j]

        y[i] += res
    return y

def fft_convolution(x: torch.Tensor, h: torch.Tensor):
    seqlen = x.shape[-1]

    # from FFT (or simply FT) convolution theorem: 
    # F{x(t) conv h(t)} = F{x(f) * h(f)} where the (*) operator is elementwise multiplication
    # Result: linear in frequency domain!

    fft_size = seqlen * 2 # both ends of the frequency domain
    x_f = torch.fft.rfft(x, n=fft_size)
    h_f = torch.fft.rfft(h, n=fft_size)
    y_f = x_f * h_f
    y = torch.fft.irfft(y_f, n=fft_size)[..., :seqlen]
    return y
