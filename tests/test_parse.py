from nba_predictor.parse import available


def player(status, reason=None, minutes="PT00M00.00S"):
    return {"status": status, "notPlayingReason": reason, "statistics": {"minutes": minutes}}


def test_men_ruled_out_are_not_available_even_when_called_active():
    assert available(player("ACTIVE", minutes="PT12M30.00S"))
    assert available(player("ACTIVE"))  # dressed, and the coach left him on the bench
    assert available(player("ACTIVE", "DNP_COACH"))
    assert not available(player("INACTIVE", "INACTIVE_INJURY"))
    assert not available(player("ACTIVE", "DND_INJURY"))
    assert not available(player("ACTIVE", "NWT_NOT_WITH_TEAM"))
