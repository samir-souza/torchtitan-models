"""NKI kernels of the Qwen3.5 port (Trainium2), each with its torch entry point and a PyTorch fallback off Neuron.

* ``gdn_nki``: the GDN core as a torch custom op (``qwen35::gdn_cte_fwd``) and the ``NkiGDNKernel`` seam.
* ``nki_gdn_fwd``: chunked gated-delta-rule forward (derived from nkilib's ``gdn_cte`` Schur variant).
* ``nki_gdn_bwd``: its backward (explicit chunked backward of ``model.gdn_bwd.gdn_backward`` on device).
* ``nki_gdn_prologue``: fused GDN prologue: short convolution + silu, l2norm(q, k), decay / beta gates, head-major
  outputs for the GDN core (forward + backward).
* ``nki_gdn_epilogue``: fused gated RMSNorm on the GDN core's head-major output (forward + backward; optional).
* ``nki_moe_dispatch``: static-capacity MoE dispatch / combine as indirect-DMA row gathers (and their backward).
* ``nki_experts``: SwiGLU expert-MLP forward + backward.
"""
