# UPI Lite On-Device Wallet

Source: NPCI UPI Lite Guidelines & RBI Circulars (https://www.npci.org.in/what-we-do/upi-lite/product-overview)

## Purpose and Offline-Friendly Flow
UPI Lite is an on-device wallet designed for small-value retail payments without requiring the user's UPI PIN at checkout. Because funds are pre-loaded from the source bank account into the local NPCI Common Library balance, UPI Lite reduces load on core banking switches and succeeds even during peak bank-server congestion.

## Per-Transaction and Wallet Balance Limits
Under RBI and NPCI enhanced limits, a single UPI Lite payment can go up to INR 1,000 per transaction, and the maximum balance held in the UPI Lite on-device wallet at any time is INR 5,000. Users can also enable UPI Lite Auto-Topup to automatically reload the wallet when the balance drops below a chosen threshold (up to 5 auto-replenishments per day, authenticated by an initial UPI PIN mandate).

## Deactivation and Unutilized Balance Refund
Because UPI Lite funds remain backed by the issuing bank ledger, users can disable UPI Lite anytime inside their PSP app; any unutilized UPI Lite balance is immediately swept back into the linked bank account with zero fee.

