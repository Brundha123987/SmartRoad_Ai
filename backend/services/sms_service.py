"""Twilio SMS alerting service with safe Demo Mode and duplicate prevention."""

from __future__ import annotations

import logging
import smtplib
from datetime import datetime
from email.message import EmailMessage
from typing import Any

import requests

from extensions import db
from models import PotholeCluster, SmsNotification

logger = logging.getLogger(__name__)


def build_pothole_alert_message(
    *,
    severity: str,
    latitude: float | None,
    longitude: float | None,
    confirmations: int,
    road_description: str | None = None,
) -> str:
    """Format an administrator SMS alert with Google Maps link, severity, and confirmation count."""
    sev = (severity or "HIGH").upper()
    if latitude is not None and longitude is not None and not (latitude == 0.0 and longitude == 0.0):
        location_text = f"https://www.google.com/maps?q={latitude:.6f},{longitude:.6f}"
    else:
        location_text = "GPS coordinates unavailable"

    desc = (
        road_description
        or "Multiple independent vehicles reported surface damage at this location."
    )
    return (
        f"SmartRoad-AI Alert: A {sev} severity pothole has been crowd-confirmed. "
        f"Location: {location_text}. Confirmations: {confirmations} vehicles. "
        f"Condition: {desc} Please inspect this road."
    )


class SmsAlertService:
    """Sends Twilio SMS alerts when configured, or logs safe Demo Mode records otherwise."""

    def __init__(
        self,
        *,
        account_sid: str = "",
        auth_token: str = "",
        from_number: str = "",
        admin_phone: str = "",
        demo_mode_flag: bool = True,
        email_enabled: bool = False,
        smtp_host: str = "smtp.gmail.com",
        smtp_port: int = 465,
        smtp_user: str = "",
        smtp_password: str = "",
        alert_email_to: str = "",
    ):
        self.account_sid = account_sid.strip()
        self.auth_token = auth_token.strip()
        self.from_number = from_number.strip()
        self.admin_phone = admin_phone.strip()
        self.demo_mode_flag = demo_mode_flag
        self.email_enabled = email_enabled
        self.smtp_host = smtp_host.strip()
        self.smtp_port = int(smtp_port)
        self.smtp_user = smtp_user.strip()
        self.smtp_password = smtp_password.strip()
        self.alert_email_to = alert_email_to.strip()

    def has_credentials(self) -> bool:
        return bool(
            self.account_sid and self.auth_token and self.from_number and self.admin_phone
        )

    def is_live_enabled(self) -> bool:
        return self.has_credentials() and not self.demo_mode_flag

    def is_email_enabled(self) -> bool:
        return bool(
            self.email_enabled
            and self.smtp_host
            and self.smtp_user
            and self.smtp_password
            and self.alert_email_to
        )

    def get_gateway_status(self) -> dict[str, Any]:
        live = self.is_live_enabled()
        email_live = self.is_email_enabled() and not live
        if live:
            mode_note = "Live Twilio SMS gateway active."
        elif email_live:
            mode_note = f"Live Email Alert gateway active ({self.alert_email_to})."
        elif self.has_credentials() and self.demo_mode_flag:
            mode_note = "Demo Mode enabled (SMS_DEMO_MODE=true); messages are logged locally and NOT sent."
        else:
            mode_note = "Demo Mode active (Twilio/Admin credentials not configured); SMS is NOT actually sent."

        return {
            "provider": "twilio" if live else ("gmail_smtp" if email_live else "twilio_demo"),
            "live_enabled": live or email_live,
            "demo_mode": not (live or email_live),
            "credentials_configured": self.has_credentials() or email_live,
            "admin_phone_configured": bool(self.admin_phone) or email_live,
            "recipient_preview": (
                self.admin_phone if live else (self.alert_email_to if email_live else (self.admin_phone or "DEMO_ADMIN (Not Configured)"))
            ),
            "message": mode_note,
        }

    @staticmethod
    def serialize_notification(row: SmsNotification) -> dict[str, Any]:
        return {
            "id": row.id,
            "cluster_id": row.cluster_id,
            "recipient": row.recipient,
            "message_body": row.message_body,
            "severity": row.severity,
            "confirmation_count": row.confirmation_count,
            "latitude": row.latitude,
            "longitude": row.longitude,
            "status": row.status,
            "demo_mode": bool(row.demo_mode),
            "actually_sent": row.status == "SENT" and not bool(row.demo_mode),
            "provider": row.provider,
            "provider_message_sid": row.provider_message_sid,
            "error_message": row.error_message,
            "created_at": row.created_at.isoformat() if row.created_at else None,
        }

    def _dispatch(
        self,
        *,
        message_body: str,
        severity: str,
        confirmation_count: int,
        latitude: float | None,
        longitude: float | None,
        cluster_id: int | None,
    ) -> SmsNotification:
        recipient = self.admin_phone if self.admin_phone else "DEMO_ADMIN"

        if not self.is_live_enabled():
            if self.is_email_enabled():
                msg = EmailMessage()
                msg["Subject"] = f"[SmartRoad-AI] {severity} Severity Pothole Alert"
                msg["From"] = self.smtp_user
                msg["To"] = self.alert_email_to
                msg.set_content(message_body)
                try:
                    with smtplib.SMTP_SSL(self.smtp_host, self.smtp_port, timeout=15) as server:
                        server.login(self.smtp_user, self.smtp_password)
                        server.send_message(msg)
                    record = SmsNotification(
                        cluster_id=cluster_id,
                        recipient=self.alert_email_to,
                        message_body=message_body,
                        severity=severity,
                        confirmation_count=confirmation_count,
                        latitude=latitude,
                        longitude=longitude,
                        status="SENT",
                        demo_mode=False,
                        provider="gmail_smtp",
                        created_at=datetime.utcnow(),
                    )
                    logger.info("Email alert sent to %s for cluster_id=%s", self.alert_email_to, cluster_id)
                except Exception as exc:
                    logger.warning("Email alert failed: %s", exc)
                    record = SmsNotification(
                        cluster_id=cluster_id,
                        recipient=self.alert_email_to,
                        message_body=message_body,
                        severity=severity,
                        confirmation_count=confirmation_count,
                        latitude=latitude,
                        longitude=longitude,
                        status="FAILED",
                        demo_mode=False,
                        provider="gmail_smtp",
                        error_message=str(exc)[:300],
                        created_at=datetime.utcnow(),
                    )
                db.session.add(record)
                db.session.commit()
                return record

            reason = (
                "Demo mode: SMS_DEMO_MODE=true; message logged only and not sent via carrier."
                if self.has_credentials()
                else "Demo mode: Twilio credentials/admin phone not configured; SMS was not actually sent."
            )
            record = SmsNotification(
                cluster_id=cluster_id,
                recipient=recipient,
                message_body=message_body,
                severity=severity,
                confirmation_count=confirmation_count,
                latitude=latitude,
                longitude=longitude,
                status="DEMO_NOT_SENT",
                demo_mode=True,
                provider="twilio_demo",
                error_message=reason,
                created_at=datetime.utcnow(),
            )
            db.session.add(record)
            db.session.commit()
            logger.info("SMS Demo Mode logged alert for cluster_id=%s", cluster_id)
            return record

        url = f"https://api.twilio.com/2010-04-01/Accounts/{self.account_sid}/Messages.json"
        try:
            resp = requests.post(
                url,
                data={
                    "To": self.admin_phone,
                    "From": self.from_number,
                    "Body": message_body,
                },
                auth=(self.account_sid, self.auth_token),
                timeout=10,
            )
            if 200 <= resp.status_code < 300:
                payload = resp.json()
                record = SmsNotification(
                    cluster_id=cluster_id,
                    recipient=self.admin_phone,
                    message_body=message_body,
                    severity=severity,
                    confirmation_count=confirmation_count,
                    latitude=latitude,
                    longitude=longitude,
                    status="SENT",
                    demo_mode=False,
                    provider="twilio",
                    provider_message_sid=payload.get("sid"),
                    created_at=datetime.utcnow(),
                )
            else:
                record = SmsNotification(
                    cluster_id=cluster_id,
                    recipient=self.admin_phone,
                    message_body=message_body,
                    severity=severity,
                    confirmation_count=confirmation_count,
                    latitude=latitude,
                    longitude=longitude,
                    status="FAILED",
                    demo_mode=False,
                    provider="twilio",
                    error_message=f"Twilio HTTP {resp.status_code}: {resp.text[:300]}",
                    created_at=datetime.utcnow(),
                )
        except requests.RequestException as exc:
            logger.warning("Twilio SMS request failed: %s", exc)
            record = SmsNotification(
                cluster_id=cluster_id,
                recipient=self.admin_phone,
                message_body=message_body,
                severity=severity,
                confirmation_count=confirmation_count,
                latitude=latitude,
                longitude=longitude,
                status="FAILED",
                demo_mode=False,
                provider="twilio",
                error_message=str(exc),
                created_at=datetime.utcnow(),
            )

        db.session.add(record)
        db.session.commit()
        return record

    def send_crowd_confirmed_alert(
        self, cluster: PotholeCluster | None
    ) -> tuple[SmsNotification | None, bool]:
        """Send a crowd-confirmation SMS at most once per PotholeCluster."""
        if cluster is None:
            return None, False

        if cluster.confirmation_status != "CROWD_CONFIRMED":
            return None, False

        # Duplicate prevention: check both cluster flag and sms_notifications history
        existing = (
            SmsNotification.query.filter(
                SmsNotification.cluster_id == cluster.id,
                SmsNotification.status.in_(("SENT", "DEMO_NOT_SENT")),
            )
            .order_by(SmsNotification.id.desc())
            .first()
        )
        if cluster.sms_sent or existing is not None:
            return existing, False

        body = build_pothole_alert_message(
            severity=cluster.severity,
            latitude=cluster.centroid_latitude,
            longitude=cluster.centroid_longitude,
            confirmations=cluster.unique_vehicle_count,
        )
        record = self._dispatch(
            message_body=body,
            severity=cluster.severity,
            confirmation_count=cluster.unique_vehicle_count,
            latitude=cluster.centroid_latitude,
            longitude=cluster.centroid_longitude,
            cluster_id=cluster.id,
        )
        if record.status in ("SENT", "DEMO_NOT_SENT"):
            cluster.sms_sent = True
            cluster.sms_sent_at = datetime.utcnow()
            db.session.commit()
        return record, True

    def send_test_alert(
        self,
        *,
        severity: str = "HIGH",
        latitude: float = 12.9716,
        longitude: float = 77.5946,
        confirmations: int = 3,
    ) -> SmsNotification:
        """Send or demo-log a manual test SMS alert for administrator verification."""
        body = build_pothole_alert_message(
            severity=severity,
            latitude=latitude,
            longitude=longitude,
            confirmations=confirmations,
            road_description="Manual administrator SMS test.",
        )
        return self._dispatch(
            message_body=body,
            severity=severity.upper(),
            confirmation_count=confirmations,
            latitude=latitude,
            longitude=longitude,
            cluster_id=None,
        )
