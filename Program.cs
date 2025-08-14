// Program.cs (top-level statements)
using TorchSharp;
using static TorchSharp.torch;

Console.WriteLine("Running a quick forward pass with TransformerMLPV2...");

var device = torch.cuda.is_available() ? torch.CUDA : torch.CPU;

// dModel and dHidden must match your block
long dModel = 512;
long dHidden = 1536;

var mlp = new SebasLM.ModelV2.TransformerMLPV2(
    name: "mlp",
    dModel: dModel,
    dHidden: dHidden,
    ffnDropoutP: 0.1,
    residDropoutP: 0.1
).to(device, ScalarType.Float32);

// Fake input: [batch=2, seq=8, dim=512]
var x = randn(new long[] { 2, 8, dModel }, device: device, dtype: ScalarType.Float32);

// Forward
using var y = mlp.forward(x);

Console.WriteLine($"Input shape : {string.Join(',', x.shape)}");
Console.WriteLine($"Output shape: {string.Join(',', y.shape)}");

// Optional: simple sanity check
if (y.shape[^1] != dModel) throw new Exception("Output last dim should equal dModel.");
Console.WriteLine("Done.");
