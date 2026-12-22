# Numerical changes in CKE

Before changing a reduction, dtype, kernel map or parity profile, read
[the contributor rules](CONTRIBUTING.md#reduction-contracts-for-v8-callers)
and run `make xray-discover XRAY_QUERY=geometry`.

Preserve valid numerical variants. Reproduce the first mismatch on identical
operands before changing arithmetic. Record backend, CPU, thread settings and
dispatch evidence. Keep all exact and tolerance gates intact. Test both old
and new contracts, then benchmark only compatible providers.
