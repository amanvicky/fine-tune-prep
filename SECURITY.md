# Security Policy

A tool to validate, inspect, split and convert chat JSONL datasets before fine-tuning an LLM.

## Reporting a vulnerability

Report vulnerabilities privately using GitHub's private vulnerability reporting for this repository (Security tab -> Report a vulnerability). Do not open a public issue for a suspected vulnerability, and never attach credentials, tokens or personal data to a report - redact first.

Especially in scope:

- Silently corrupting or dropping training examples during conversion
- Writing outside the requested output path, or following symlinks out of it
- Leaking dataset contents into logs or error messages

## Supported versions

The latest code on the default branch is supported. Fixes land there first.
This is a personal project; support is best-effort.
