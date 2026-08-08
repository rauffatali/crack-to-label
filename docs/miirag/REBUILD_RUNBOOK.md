# MIIRAG reproducible rebuild and recovery runbook

**Status:** Living document. Update this file whenever a MIIRAG milestone changes a command, dependency, frozen artifact, evaluation policy, model lifecycle rule, application-integration step, feedback procedure, or recovery procedure.

**Last verified milestone:** EdmCrack600 V0 is trained and evaluated, the exact registered V0 checkpoint loads successfully through the live Crack-to-Label backend, V0 inference renders correctly in the React annotator, Human Loop capture has been enabled with a clean zero-record start, and the first controlled `accepted` feedback record has completed successfully.

**Purpose:** This is the operational source of truth for rebuilding the MIIRAG work on the `miirag-human-loop` branch. It records the actual commands, frozen identities, runtime versions, artifacts, metrics, policies, troubleshooting steps, and verified application workflow so the experiment can be repeated without reconstructing it from chat history.

---

## RECOVERY NOTE

The authoritative historical content remains the version from commit `dbaebb654da1e885001813690589b82cda26294e`. Before making further documentation edits, restore or reconstruct from that commit and append the new-VM migration and five-record integration-test sections.
