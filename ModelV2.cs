// MlpBlocksV2.cs
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace SebasLM.ModelV2
{
    // ---------------------------
    // RMSNorm with learnable weight (V2)
    // ---------------------------
    public sealed class RMSNormV2 : Module<Tensor, Tensor>
    {
        private readonly Parameter _weight;
        private readonly double _eps;

        /// <param name="dim">Feature dimension (last dim of x)</param>
        public RMSNormV2(string name, long dim, double eps = 1e-6) : base(name)
        {
            _eps = eps;
            _weight = Parameter(ones(dim, dtype: ScalarType.Float32));
            RegisterComponents();
        }

        public override Tensor forward(Tensor x)
        {
            // TorchSharp (<1.0) typically uses mean(dims, keepdim)
            using var sq = x.pow(2);
            using var m = sq.mean(new long[] { -1 }, keepdim: true);
            using var rms = m.add(_eps).sqrt();
            using var y = x / rms;            // [..., d]
            return y * _weight;                  // broadcast over last dim
        }
    }

    // ---------------------------
    // SwiGLU feed-forward block (V2)
    // ---------------------------
    public sealed class SwiGLUV2 : Module<Tensor, Tensor>
    {
        private readonly Linear _wGate;
        private readonly Linear _wUp;
        private readonly Linear _wDown;
        private readonly Dropout _dropout;

        public long DModel { get; }
        public long DHidden { get; }

        /// <param name="dModel">Input feature dim</param>
        /// <param name="dHidden">Hidden dim; down maps back to dModel</param>
        public SwiGLUV2(string name, long dModel, long dHidden, double dropoutP = 0.0) : base(name)
        {
            DModel = dModel;
            DHidden = dHidden;

            _wGate = Linear(dModel, dHidden, hasBias: true);
            _wUp = Linear(dModel, dHidden, hasBias: true);
            _wDown = Linear(dHidden, dModel, hasBias: true);
            _dropout = Dropout(dropoutP);

            RegisterComponents();
        }

        public override Tensor forward(Tensor x)
        {
            using var gate = functional.silu(_wGate.forward(x)); // SiLU = Swish-1
            using var up = _wUp.forward(x);
            using var fused = gate * up;                           // elementwise
            using var outT = _wDown.forward(fused);
            return _dropout.forward(outT);
        }
    }

    // ---------------------------
    // Transformer-style MLP block (V2): x + Drop( FFN( RMSNorm(x) ) )
    // ---------------------------
    public sealed class TransformerMLPV2 : Module<Tensor, Tensor>
    {
        private readonly RMSNormV2 _norm;
        private readonly SwiGLUV2 _ffn;
        private readonly Dropout _residDrop;

        /// <param name="dModel">Model (feature) dimension</param>
        /// <param name="dHidden">Hidden dimension inside SwiGLU</param>
        /// <param name="ffnDropoutP">Dropout inside the FFN</param>
        /// <param name="residDropoutP">Dropout on the residual output</param>
        public TransformerMLPV2(string name, long dModel, long dHidden, double ffnDropoutP = 0.0, double residDropoutP = 0.0)
            : base(name)
        {
            _norm = new RMSNormV2($"{name}.rmsnorm", dModel, 1e-6);
            _ffn = new SwiGLUV2($"{name}.swiglu", dModel, dHidden, ffnDropoutP);
            _residDrop = Dropout(residDropoutP);

            RegisterComponents();
        }

        public override Tensor forward(Tensor x)
        {
            using var nx = _norm.forward(x);
            using var ff = _ffn.forward(nx);
            using var drop = _residDrop.forward(ff);
            return x + drop;   // residual
        }
    }
}
