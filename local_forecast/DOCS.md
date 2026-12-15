# Local Forecast Engine

This app is the local CPU engine for the [Local Forecast integration](https://github.com/Elijaht-dev/local-forecast). Forecast Lab and its dashboard card are included in that integration.

**Breaking update from the original beta.** Back up Home Assistant and the app before upgrading. Keep the old database. Recreate projects and review automations and Energy references. Remove the old standalone card resource. Restore the matching versions and backup to roll back.

1. Start the app and leave the network port unset for a local installation. The app creates its own secret and identity in the persistent data directory.
2. Install the matching integration, restart Home Assistant and confirm discovery under **Settings → Devices & services**. If discovery is missing, restart this app to resend the announcement. Check the log for confirmation.
3. In **Forecast Lab**, select a recorded sensor and an objective. Start with **Adaptive**, run a preview, save a named project and enable publishing. No model download is needed. Add the bundled card in the dashboard editor.

The app keeps 90 days of observations, forecasts, dated inputs and trial history by default. Keep enough history for the selected horizon and the 28-day comparison period. Two worker threads are the default. Reduce the thread count on a busy machine. Download neural models only after reviewing the memory estimate and license.

For manual pairing only, set an API token with at least 24 random, non-whitespace ASCII characters. Keep it private. Changing the token requires updating the connection. For backups include the app and Home Assistant together. Stop the app before manually copying the data directory.
