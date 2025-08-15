using TorchSharp.Modules;         // Common layer classes like Linear, Dropout, etc.
using static TorchSharp.torch;     // Allows direct calls like randn(), ones() without prefix
using static TorchSharp.torch.nn;  // Allows direct calls to nn layers like Linear(), Dropout()

namespace SebasLM.ModelV2
{
    // ---------------------------
    // RMSNorm with learnable weight (V2)
    // ---------------------------
    public sealed class RMSNormV2 : Module<Tensor, Tensor>
    {
        private readonly Parameter _weight;  // Learnable scale parameter
        private readonly double _eps;        // Epsilon for numerical stability

        /// <param name="dim">Feature dimension (last dim of x)</param>
        public RMSNormV2(string name, long dim, double eps = 1e-6) : base(name)
        {
            _eps = eps;

            // Parameter() wraps a tensor so that TorchSharp treats it as learnable
            // ones(dim) creates a vector of 1's, size = feature dimension
            _weight = Parameter(ones(dim, dtype: ScalarType.Float32));

            // Registers parameters so they show up in model.parameters()
            RegisterComponents();
        }

        public override Tensor forward(Tensor x)
        {
            // Square all elements (x²)
            using var sq = x.pow(2);

            // Mean over last dimension (-1), keepdim:true to preserve shape
            using var m = sq.mean(new long[] { -1 }, keepdim: true);

            // Root mean square: sqrt(mean + eps)
            using var rms = m.add(_eps).sqrt();

            // Normalize: x / RMS
            using var y = x / rms; // [..., dim] shape preserved

            // Scale each feature by its learnable weight (broadcasted over batch/sequence)
            return y * _weight;
        }
    }

    // ---------------------------
    // SwiGLU feed-forward block (V2)
    // ---------------------------
    public sealed class SwiGLUV2 : Module<Tensor, Tensor>
    {
        private readonly Linear _wGate;  // First projection for the gating branch
        private readonly Linear _wUp;    // Second projection for the main branch
        private readonly Linear _wDown;  // Projection back to original dim
        private readonly Dropout _dropout;

        public long DModel { get; }   // Input/output feature dim
        public long DHidden { get; }  // Hidden layer feature dim

        /// <param name="dModel">Input feature dim</param>
        /// <param name="dHidden">Hidden dim; down maps back to dModel</param>
        public SwiGLUV2(string name, long dModel, long dHidden, double dropoutP = 0.0) : base(name)
        {
            DModel = dModel;
            DHidden = dHidden;

            // Linear(in_features, out_features, hasBias)
            _wGate = Linear(dModel, dHidden, hasBias: true);
            _wUp = Linear(dModel, dHidden, hasBias: true);
            _wDown = Linear(dHidden, dModel, hasBias: true);

            // Dropout(p): randomly zeroes elements with probability p
            _dropout = Dropout(dropoutP);

            RegisterComponents();
        }

        public override Tensor forward(Tensor x)
        {
            // Gating branch: linear → SiLU activation (Swish-1)
            using var gate = functional.silu(_wGate.forward(x));

            // Main branch: linear, no activation
            using var up = _wUp.forward(x);

            // Element-wise multiplication (gating)
            using var fused = gate * up;

            // Project back down to dModel
            using var outT = _wDown.forward(fused);

            // Apply dropout and return
            return _dropout.forward(outT);
        }
    }

    // ---------------------------
    // Transformer-style MLP block (V2)
    // Pattern: x + Drop( FFN( RMSNorm(x) ) )
    // ---------------------------
    public sealed class TransformerMLPV2 : Module<Tensor, Tensor>
    {
        private readonly RMSNormV2 _norm;     // Pre-normalization
        private readonly SwiGLUV2 _ffn;       // Feed-forward block
        private readonly Dropout _residDrop;  // Dropout for residual branch

        /// <param name="dModel">Model (feature) dimension</param>
        /// <param name="dHidden">Hidden dimension inside SwiGLU</param>
        /// <param name="ffnDropoutP">Dropout inside the FFN</param>
        /// <param name="residDropoutP">Dropout on the residual output</param>
        public TransformerMLPV2(
            string name,
            long dModel,
            long dHidden,
            double ffnDropoutP = 0.0,
            double residDropoutP = 0.0
        ) : base(name)
        {
            // RMSNorm: normalizes features per token
            _norm = new RMSNormV2($"{name}.rmsnorm", dModel, 1e-6);

            // SwiGLU FFN: processes normalized features
            _ffn = new SwiGLUV2($"{name}.swiglu", dModel, dHidden, ffnDropoutP);

            // Dropout on residual branch after FFN
            _residDrop = Dropout(residDropoutP);

            RegisterComponents();
        }

        public override Tensor forward(Tensor x)
        {
            // Normalize input
            using var nx = _norm.forward(x);

            // Apply feed-forward
            using var ff = _ffn.forward(nx);

            // Dropout on FFN output
            using var drop = _residDrop.forward(ff);

            // Add residual connection: output = x + transformed(x)
            return x + drop;
        }
    }
}
