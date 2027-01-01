import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import brevitas.nn as qnn

def generate_rf_dataset(samples_per_class=400, seq_len=64, snr_db=12):
    X, y = [], []
    noise_power = 10 ** (-snr_db / 10)
    rng = np.random.default_rng(42)

    constellations = {
        0: np.array([-1+0j, 1+0j]),
        1: np.array([-1-1j, -1+1j, 1-1j, 1+1j]) / np.sqrt(2),
        2: np.array([i + 1j*q for i in [-3,-1,1,3] for q in [-3,-1,1,3]]) / np.sqrt(10)
    }

    for label, const in constellations.items():
        for _ in range(samples_per_class):
            symbols = rng.choice(const, size=seq_len)
            noise = np.sqrt(noise_power / 2) * (rng.standard_normal(seq_len) + 1j * rng.standard_normal(seq_len))
            iq = symbols + noise
            frame = np.vstack([iq.real, iq.imag]).astype(np.float32)
            X.append(frame)
            y.append(label)

    return torch.tensor(np.array(X)), torch.tensor(np.array(y), dtype=torch.long)

class QuantRFClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.quant_inp = qnn.QuantIdentity(bit_width=8, return_quant_tensor=True)
        self.conv1 = qnn.QuantConv1d(
            in_channels=2, out_channels=8, kernel_size=4, stride=2,
            weight_bit_width=8, bias=False, return_quant_tensor=True
        )
        self.relu1 = qnn.QuantReLU(bit_width=8, return_quant_tensor=True)
        self.pool = nn.AdaptiveAvgPool1d(4)
        self.fc = qnn.QuantLinear(8 * 4, 3, weight_bit_width=8, bias=False)

    def forward(self, x):
        x = self.quant_inp(x)
        x = self.relu1(self.conv1(x))
        x = self.pool(x.value)
        x = x.view(x.size(0), -1)
        return self.fc(x)

def main():
    print("Generating RF IQ Signal Dataset (BPSK, QPSK, 16-QAM)...")
    X, y = generate_rf_dataset()
    loader = DataLoader(TensorDataset(X, y), batch_size=32, shuffle=True)

    model = QuantRFClassifier()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    print("Training Quantized 1D-CNN (Brevitas QAT)...")
    for epoch in range(15):
        correct, total = 0, 0
        for bx, by in loader:
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            correct += (out.argmax(1) == by).sum().item()
            total += by.size(0)
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1:02d}/15 | Accuracy: {100 * correct / total:.2f}%")

    model.eval()
    os.makedirs("artifacts", exist_ok=True)

    int_weights = model.conv1.quant_weight().int().detach().cpu().numpy().astype(np.int8)
    np.save("artifacts/conv1_int8_weights.npy", int_weights)

    with torch.no_grad():
        q_in = model.quant_inp(X[:20])
        int_inputs = q_in.int().detach().cpu().numpy().astype(np.int8)
        np.save("artifacts/rf_int8_inputs.npy", int_inputs)
        np.save("artifacts/rf_labels.npy", y[:20].numpy())

    meta = {
        "classes": ["BPSK", "QPSK", "16-QAM"],
        "conv1_weight_shape": list(int_weights.shape),
        "input_shape": list(int_inputs.shape),
        "bit_width": 8
    }
    with open("artifacts/model_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print("\nSaved INT8 hardware artifacts to ~/edge-ai-fpga/ml/artifacts/:")
    print(f" - conv1_int8_weights.npy {int_weights.shape}")
    print(f" - rf_int8_inputs.npy     {int_inputs.shape}")

if __name__ == "__main__":
    main()
