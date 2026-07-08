# App Troubleshooting Guide

## First steps for any app issue
1. Check the system status page for known incidents (agents: use the system status tool).
2. Ask the customer to update to the latest app version.
3. Clear the app cache: Settings > Storage > Clear Cache (does not delete user data).

## Crashes on a specific screen
- Crashes limited to one screen (e.g. Reports, Checkout) usually indicate a known incident or corrupted local cache. Check system status first; if there is a known incident, share the incident status and expected resolution time instead of generic troubleshooting.
- If no known incident: clear cache, then reinstall. If the crash persists, collect the app version, device model and OS version and escalate to engineering with those details.

## Login issues
- "Invalid credentials" after several attempts may mean the account is locked (see account lockout policy). A password reset clears the lockout.

## Sync issues
- Data syncs every 15 minutes on Basic and in real time on Pro/Enterprise. A sync delay under 15 minutes on Basic is expected behaviour, not a bug.
