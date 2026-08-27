import pytest

from fraudpipe.domain.transaction import Transaction

SPARKOV_ROW = {
    "": "0",
    "trans_date_trans_time": "2019-01-01 00:00:18",
    "cc_num": "2703186189652095",
    "merchant": "fraud_Rippin, Kub and Mann",
    "category": "misc_net",
    "amt": "4.97",
    "first": "Jennifer",
    "last": "Banks",
    "gender": "F",
    "street": "561 Perry Cove",
    "city": "Moravian Falls",
    "state": "NC",
    "zip": "28654",
    "lat": "36.0788",
    "long": "-81.1781",
    "city_pop": "3495",
    "job": "Psychologist, counselling",
    "dob": "1988-03-09",
    "trans_num": "0b242abb623afc578575680df30655b9",
    "unix_time": "1325376018",
    "merch_lat": "36.011293",
    "merch_long": "-82.048315",
    "is_fraud": "0",
}


class TestTransactionFromSparkovRow:
    def test_parses_raw_csv_row_into_typed_fields(self) -> None:
        txn = Transaction.from_sparkov_row(SPARKOV_ROW)

        assert txn.trans_num == "0b242abb623afc578575680df30655b9"
        assert txn.merchant == "fraud_Rippin, Kub and Mann"
        assert txn.category == "misc_net"
        assert txn.amt == pytest.approx(4.97)
        assert txn.lat == pytest.approx(36.0788)
        assert txn.long == pytest.approx(-81.1781)
        assert txn.merch_lat == pytest.approx(36.011293)
        assert txn.merch_long == pytest.approx(-82.048315)
        assert txn.city_pop == 3495
        assert txn.job == "Psychologist, counselling"
        assert txn.dob == "1988-03-09"
        assert txn.is_fraud == 0
        assert txn.ts == "2019-01-01T00:00:18"

    def test_card_number_is_hashed_never_stored_raw(self) -> None:
        txn = Transaction.from_sparkov_row(SPARKOV_ROW)

        assert txn.cc_num_hash != SPARKOV_ROW["cc_num"]
        assert len(txn.cc_num_hash) == 64  # sha-256 hex
        # deterministic: same card → same hash (needed for per-customer aggregates)
        assert txn.cc_num_hash == Transaction.from_sparkov_row(SPARKOV_ROW).cc_num_hash


class TestTransactionValidation:
    def test_unparseable_field_raises_domain_error_naming_the_field(self) -> None:
        from fraudpipe.domain.errors import InvalidTransactionError

        bad = dict(SPARKOV_ROW, amt="not-a-number")
        with pytest.raises(InvalidTransactionError, match="amt"):
            Transaction.from_sparkov_row(bad)

    def test_missing_required_field_raises_domain_error(self) -> None:
        from fraudpipe.domain.errors import InvalidTransactionError

        bad = {k: v for k, v in SPARKOV_ROW.items() if k != "trans_num"}
        with pytest.raises(InvalidTransactionError, match="trans_num"):
            Transaction.from_sparkov_row(bad)

    def test_negative_amount_rejected(self) -> None:
        from fraudpipe.domain.errors import InvalidTransactionError

        bad = dict(SPARKOV_ROW, amt="-5.00")
        with pytest.raises(InvalidTransactionError, match="amt"):
            Transaction.from_sparkov_row(bad)
