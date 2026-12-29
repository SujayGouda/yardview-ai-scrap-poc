# Verified execution

The source code was exercised against the official pinned model weights using a CPU-only PyTorch 2.7.1 installation. The generated overhead and rear truck images each produced 10 returned regions from the real detector at 0.25 box/text thresholds with the original model preprocessing size. These are predictions, not validated correct detections; some regions and category labels are visibly incorrect.

The depth fixture was executed via the local HTTP API. With a 6.0 × 2.4 m virtual bed, density 450 kg/m³ and 25 mm height threshold, the computed synthetic result was 6.89362 m³ and 3.10213 t (not a physical measurement).

Geometry unit checks, input validation and upload API tests passed. Full browser visual verification remains incomplete because the browser binary could not be installed in the validation environment. Source code has no static detection output. Actual images must be validated against independent ground truth.

Private field validation artifacts are excluded from this deployment package. This release is a proof of concept, not a production accuracy claim.
