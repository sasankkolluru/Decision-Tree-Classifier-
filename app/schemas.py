from pydantic import BaseModel, Field


class PassengerInput(BaseModel):
    Pclass: int = Field(ge=1, le=3)
    Sex: str = Field(pattern="^(male|female)$")
    Age: float | None = Field(default=None, ge=0, le=120)
    SibSp: int = Field(ge=0, le=20)
    Parch: int = Field(ge=0, le=20)
    Fare: float = Field(ge=0)
    Embarked: str | None = Field(default=None, pattern="^(S|C|Q)?$")
    Name: str = Field(default="Passenger, Mr. Unknown", min_length=1)
    Ticket: str = Field(default="UNKNOWN")
    Cabin: str | None = None


class PredictionResponse(BaseModel):
    survived: int
    survival_probability: float
    prediction_label: str
    model_version: str
