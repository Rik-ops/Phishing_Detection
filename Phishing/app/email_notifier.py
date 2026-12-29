# app/email_notifier.py
import smtplib
from email.message import EmailMessage
import html
import traceback
from app.config import SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASS, ALERT_FROM, ALERT_TO
import logging

logger = logging.getLogger("email_notifier")

def send_email_alert(message_text: str, classification: dict, meta: dict = None) -> bool:
    recipients = [r.strip() for r in (ALERT_TO or "").split(",") if r.strip()]
    if not recipients:
        logger.warning("No ALERT_TO configured; skipping email.")
        return False
    subj = f"[HOGN29 ALERT] Phishing detected (p={classification.get('probability',0):.2f})"
    safe_msg = html.escape(message_text)
    body_html = f"<h3>HOGN29 Phishing Alert</h3><p><strong>Probability:</strong> {classification.get('probability',0):.2f}</p><pre>{safe_msg}</pre>"
    if meta:
        body_html += "<h4>Meta</h4><ul>"
        for k,v in meta.items():
            body_html += f"<li><b>{html.escape(str(k))}:</b> {html.escape(str(v))}</li>"
        body_html += "</ul>"
    body_text = f"HOGN29 Alert\nProbability: {classification.get('probability',0):.2f}\n\nMessage:\n{message_text}\n"
    try:
        msg = EmailMessage()
        msg['Subject'] = subj
        msg['From'] = ALERT_FROM
        msg['To'] = ", ".join(recipients)
        msg.set_content(body_text)
        msg.add_alternative(body_html, subtype='html')
        with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=20) as smtp:
            smtp.ehlo()
            try:
                smtp.starttls()
                smtp.ehlo()
            except Exception:
                pass
            if SMTP_USER and SMTP_PASS:
                smtp.login(SMTP_USER, SMTP_PASS)
            smtp.send_message(msg)
        logger.info("Sent alert to %s", recipients)
        return True
    except Exception as e:
        logger.error("Failed to send email: %s", e)
        logger.debug(traceback.format_exc())
        return False
