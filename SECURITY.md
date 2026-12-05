# Security Policy & Threat Model

## Core Security Invariants
1. **Loopback-only binding**: Local Ollama (`127.0.0.1:11435`) and Open WebUI (`127.0.0.1:3012`) must never bind to `0.0.0.0` or LAN interfaces.
2. **No global SSH weakening**: Never enable global `AllowTcpForwarding yes` on the cloud VPS. Use a dedicated `/usr/sbin/nologin` user restricted by both `sshd_config.d` `Match User` and `authorized_keys` `restrict,port-forwarding,permitlisten`.
3. **Public repository hygiene**: Never commit real IPs, hostnames, private keys, `.env` files, or production knowledge-base dumps.
