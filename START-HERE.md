# EP006 • GPU agent handoff

Unzip into a fresh project on your GPU machine. Open a coding agent there and paste the following instruction. This bundle is a build specification with evaluation tools. The agent implements the training pipeline on your machine.

> Read MotorNote-Research-Spec.md in full. Execute the research phase autonomously on this local GPU computer. Treat the protocol, data exclusions, frozen baseline, one-shot evaluation and medal table as binding. Start with environment discovery and the public dataset provenance audit. Write, test, run and document the complete training pipeline. Use benchmark.py unchanged for the final primary comparison. Keep source data private, avoid paid services, never upload recordings or weights, and never invent results. Use validation only for iteration. If resources are tight, reduce batch size or search breadth and document that choice. Preserve checkpoints, logs, decisions and failures. Finish with a reproducible scorecard, honest outcome and best checkpoint. Only after the locked evaluation, export and parity-test the selected model for mobile. Do not modify the existing KMP project until the integration criteria are satisfied. If that project is absent, create the integration bundle and report the missing input. Work through recoverable errors. If a blocking issue remains, document it and finish all independent work.

The old mobile prototype is optional for research. To supply it later, extract MotorNote-source.zip alongside this folder and point the agent at its MotorNote root. Its original specification is historical. Follow the research spec here.

A quick local check is available before handing off.

```sh
python -m unittest
python benchmark.py /path/to/manifest.csv
```

The second command requires the upstream manifest from the revision described in the spec. No model weights, third-party clips or private vehicle recordings are bundled.
