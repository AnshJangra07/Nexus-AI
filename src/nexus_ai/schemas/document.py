from datetime import datetime
from pydantic import BaseModel, ConfigDict


class DocumentUploadResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str
    filename: str
    file_type: str
    file_size: int
    sha256: str
    status: str
    uploaded_at: datetime