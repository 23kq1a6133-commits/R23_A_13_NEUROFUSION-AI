from typing import Literal, Optional

from pydantic import BaseModel, Field

CameraKind = Literal["smartphone", "rtsp", "nvr", "webcam"]


class CameraIn(BaseModel):
    camera_id: str = Field(pattern=r"^[A-Za-z0-9_\-]{1,40}$")
    name: str = Field(min_length=1, max_length=80)
    type: CameraKind
    url: Optional[str] = Field(default=None, max_length=500, description="Credentials are masked before storing")


class AlertStatusIn(BaseModel):
    status: Literal["acknowledged", "resolved"]


class LoginIn(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=1024)
