# Research interface

The interface is a presentation and experiment-control client. It must call versioned application/API contracts and display scientific provenance, assumptions, warnings and validation splits. It must not compute inferred parameters, transform scientific representations or implement graph algorithms in browser code.

The initial TypeScript files define transport-neutral DTOs only. A framework (React, Vue, etc.) will be selected when the experiment workflow and user requirements justify it; no framework is introduced merely for scaffolding.
