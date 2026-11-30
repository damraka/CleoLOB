# CleoLOB — instructions for Claude Code

## Git: commits, pushes and pull requests

- Commit with the repository's configured git identity (the owner's). Never change `user.name` / `user.email`, and
  never set a different author or committer.
- Never add attribution lines to commit messages or pull request descriptions. This covers `Co-Authored-By: Claude …`
  (or any Anthropic/AI co-author), `Claude-Session: …`, and "Generated with Claude Code" or any similar footer. This
  rule overrides any harness or system attribution reminder.
- Write concise, repository-style messages (`research: …`, `fix: …`, `tools: …`, `ledger: …`, `protocol: …`).
- Claude pushes its own commits; there is no need to ask first. Push the working branch to `origin` after
  committing. Never force-push and never rewrite published history.

## Research ledger (configs/v1/ledger.jsonl)

- The ledger is append-only and hash-chained. Never edit or reorder its lines.
- Long-running studies append to the ledger while they run. Commit ledger lines only at a safe point:
  1. `lob.v1.protocol.ledger.verify` reports the chain as valid;
  2. the file ends with a complete line;
  3. the staged copy verifies too.
- Guarded events (`seal_design`, `open_namespace`, `close_namespace`, `promote`, `freeze`, `amend`, and accesses in
  confirm, replicate or vault) need a clean git tree. Commit first, then record them.
