"""JSON-serializable answer values."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class Complex(BaseModel):
    """A complex number in JSON form."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    re: float
    im: float

    def to_complex(self) -> complex:
        return complex(self.re, self.im)


# A real or complex scalar, or an arbitrarily nested list of them (vectors, matrices, ...).
type NumericValue = float | Complex | list[NumericValue]
