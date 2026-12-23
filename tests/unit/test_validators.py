"""Booking field validator tests."""

import datetime as dt

import pytest

from app.utils.validators import (
    FieldValidationError,
    parse_iso_date,
    parse_time_24h,
    validate_date_window,
    validate_email,
    validate_full_name,
    validate_slot_time,
)


def test_valid_values() -> None:
    assert validate_full_name("  Prabhat   Kumar Sardar ") == "Prabhat Kumar Sardar"
    assert validate_full_name("Mary-Jane O'Neil") == "Mary-Jane O'Neil"
    assert validate_email("prabhat@example.com") == "prabhat@example.com"
    assert parse_iso_date("2030-01-15") == dt.date(2030, 1, 15)
    assert parse_time_24h("14:30") == dt.time(14, 30)


@pytest.mark.parametrize("email", ["prabhat@", "not-an-email", "a@b", "two@@example.com"])
def test_invalid_email(email: str) -> None:
    with pytest.raises(FieldValidationError) as info:
        validate_email(email)
    assert info.value.field == "email"


@pytest.mark.parametrize("name", ["", "x", "1234", "John_Doe!"])
def test_invalid_name(name: str) -> None:
    with pytest.raises(FieldValidationError):
        validate_full_name(name)


def test_date_window() -> None:
    today = dt.date(2030, 1, 10)
    assert validate_date_window(dt.date(2030, 1, 10), today, 90) == dt.date(2030, 1, 10)
    with pytest.raises(FieldValidationError, match="in the past"):
        validate_date_window(dt.date(2030, 1, 9), today, 90)
    with pytest.raises(FieldValidationError, match="90 days"):
        validate_date_window(dt.date(2030, 6, 1), today, 90)


def test_slot_time() -> None:
    assert validate_slot_time(dt.time(9, 0), 30, 9, 18) == dt.time(9, 0)
    assert validate_slot_time(dt.time(17, 30), 30, 9, 18) == dt.time(17, 30)
    with pytest.raises(FieldValidationError, match="boundaries"):
        validate_slot_time(dt.time(10, 15), 30, 9, 18)
    with pytest.raises(FieldValidationError, match="between"):
        validate_slot_time(dt.time(8, 30), 30, 9, 18)
    with pytest.raises(FieldValidationError, match="between"):
        validate_slot_time(dt.time(18, 0), 30, 9, 18)


@pytest.mark.parametrize("value", ["25:00", "noon", "11am"])
def test_unparseable_time(value: str) -> None:
    with pytest.raises(FieldValidationError):
        parse_time_24h(value)
