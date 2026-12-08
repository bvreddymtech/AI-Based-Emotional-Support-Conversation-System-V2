# Ethics and Safety Notes
- Public dataset only (ESConv); no personal data collected. If you run a human study, get informed consent, keep it anonymous, and exclude people in acute distress.
- Always show the disclaimer in the UI (done in `app.py` and `chat_cli.py`).
- Crisis language -> fixed safe message with helplines (edit `src/safety.py` for the region; Tele-MANAS 14416 for India).
- No diagnosis, medication or treatment advice; outputs are scanned for such patterns.
- Report failure cases and limits openly in the final report.
