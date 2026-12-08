"""Notification fan-out: in-app always, email when SMTP is configured.

Email delivery is best-effort and never raises, so a broken SMTP configuration
can never break complaint submission.
"""
from __future__ import annotations

import smtplib
import ssl
from email.message import EmailMessage
from typing import Optional

from config import Config
from extensions import db
from models import Notification, User


def send_notification(
    user_id: int,
    message: str,
    complaint_id: Optional[int] = None,
    type: str = "info",
) -> dict:
    """Create an in-app notification and mirror it by email when possible."""
    notification = Notification(
        user_id=user_id, complaint_id=complaint_id, message=message, type=type
    )
    db.session.add(notification)
    db.session.commit()
    return {
        "in_app": True,
        "email": _maybe_send_email(user_id, message),
        "notification_id": notification.id,
    }


def _maybe_send_email(user_id: int, message: str) -> bool:
    """Send an email copy if SMTP is configured and the user has an address."""
    if not Config.SMTP_HOST:
        return False
    user = db.session.get(User, user_id)
    if user is None or not user.email:
        return False
    try:
        email = EmailMessage()
        email["Subject"] = "Smart College Helpdesk notification"
        email["From"] = Config.SMTP_FROM
        email["To"] = user.email
        email.set_content(message)
        context = ssl.create_default_context()
        with smtplib.SMTP(Config.SMTP_HOST, Config.SMTP_PORT, timeout=10) as server:
            if Config.SMTP_USE_TLS:
                server.starttls(context=context)
            if Config.SMTP_USER:
                server.login(Config.SMTP_USER, Config.SMTP_PASSWORD)
            server.send_message(email)
        return True
    except Exception:
        return False
