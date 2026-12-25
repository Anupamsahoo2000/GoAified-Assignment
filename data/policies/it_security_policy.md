# IT Information Security Policy

## Authentication and Multi-Factor Authentication (MFA)
All Acme Corp accounts—including SSO, email, cloud consoles, and source code repositories—require Multi-Factor Authentication. Hardware security keys (such as YubiKey 5C NFC) are mandatory for Engineering, Security, and IT Systems Administrator roles.

### Password Standards
Passphrases must be at least 16 characters long and stored in the company-approved password manager. Password reuse across corporate and personal accounts is strictly prohibited.

## VPN and Remote Network Access
Access to internal services (`*.acme-corp.internal`), production VPCs, and HR/finance portals requires an active corporate WireGuard VPN connection.

### VPN Certificate Renewal
WireGuard client certificates expire every 90 days and auto-renew through the Acme Device Agent. If a TLS handshake timeout or certificate renewal failure occurs, open a high-priority IT ticket immediately and do not share profile files over email or chat.

## Device Encryption and Endpoint Protection
All company laptops and workstations must have full-disk encryption (FileVault on macOS, BitLocker on Windows/Linux LUKS) enabled and verified via MDM. Auto-lock screen timeout must be set to no longer than 5 minutes of inactivity.

## Incident Reporting
Suspected phishing, lost devices, or credential exposure must be reported to Security and IT within 1 hour by filing a high-priority IT security ticket or contacting the on-call security channel.
