"""Reviewed access rules for the fixed eight-stop California itinerary."""

from datetime import date, timedelta

REVIEWED_ON = "2026-11-12"
CEDAR_GROVE_CLOSURE = date(2026, 11, 13)
SEKI_HOURS = "https://www.nps.gov/seki/planyourvisit/hours.htm"
SEKI_CLOSURE = "https://www.nps.gov/seki/planyourvisit/conditions.htm"
GOLDEN_GATE_PARKING = (37.807517, -122.474537)
GRANT_GROVE_PARKING = (36.740050, -118.962787)
GOLDEN_GATE_PARKING_URL = "https://www.goldengate.org/bridge/visiting-the-bridge/directions-parking/"
GRANT_GROVE_ROADS = "https://www.nps.gov/seki/planyourvisit/road-conditions.htm"
GRANT_GROVE_HOURS = "https://www.nps.gov/seki/planyourvisit/visitorcenters.htm"
GRANT_GROVE_VISIT = "https://www.nps.gov/thingstodo/visit-kings-canyon-visitor-center.htm"
VISIT_SOURCES = {
    "golden_gate_bridge": "https://www.goldengate.org/bridge/visiting-the-bridge/bikes-pedestrians/",
    "stanford_university_main_quad": "https://osep.stanford.edu/policies/policy-regarding-use-main-quadrangle-memorial-court",
    "yosemite_national_park": "https://www.nps.gov/yose/planyourvisit/hours.htm",
    "sequoia_national_park": SEKI_HOURS,
    "kings_canyon_national_park": SEKI_HOURS,
    "point_lobos_state_natural_reserve": "https://www.parks.ca.gov/?page_id=571",
    "stearns_wharf": "https://santabarbaraca.gov/things-do/waterfront/about-stearns-wharf",
    "griffith_observatory": "https://griffithobservatory.lacity.gov/visit/getting-here/",
}


def california_visit_access(start_date, day_assignments, *, place_points=None):
    """Project sourced hours and stated transfer allowances onto local calendar days."""
    start = date.fromisoformat(start_date)
    if day_assignments.keys() != VISIT_SOURCES.keys():
        raise ValueError("official_visit_hours_stop_set_mismatch")
    place_points = place_points or {}
    rows = {}
    for stop, day in day_assignments.items():
        visit_date = start + timedelta(days=day - 1)
        row = {
            "date": visit_date.isoformat(),
            "verified_on": REVIEWED_ON,
            "source_url": VISIT_SOURCES[stop],
            "access_source_url": None,
            "opens": 0,
            "closes": 1440,
            "last_entry": None,
            "transfer_minutes_each_way": 0,
            "blocking_code": None,
            "blocking_message": None,
            "scope": "National park grounds open 24 hours. Facilities, trails and seasonal roads have separate rules.",
        }
        if stop == "golden_gate_bridge":
            # Use the shorter of the two official seasonal windows. It also
            # fits the published earlier summer weekday closure at 20:00.
            row.update(
                opens=300,
                closes=1110,
                scope="East sidewalk: 05:00–18:30 standard time; typically until 21:00 in daylight time. Uses the shorter window.",
                access_source_url=GOLDEN_GATE_PARKING_URL,
                blocking_code="bridge_visit_parking_connection_required",
                blocking_message="The retained road waypoint is on the bridge. A pedestrian visit needs an official parking or drop-off connection.",
            )
            if place_points.get(stop) == GOLDEN_GATE_PARKING:
                row.update(
                    opens=420,
                    transfer_minutes_each_way=5,
                    blocking_code=None,
                    blocking_message=None,
                    scope="Southeast visitor parking: 07:00–21:00, maximum 3 hours. East sidewalk closes at 18:30 standard time; this schedule uses that earlier closing time.",
                )
        elif stop == "stanford_university_main_quad":
            row.update(
                opens=None,
                closes=None,
                scope="Outdoor pedestrian visit. Stanford publishes no fixed Quad hours in this policy. Classrooms and offices are private.",
                transfer_minutes_each_way=10,
            )
        elif stop == "kings_canyon_national_park":
            row.update(
                scope="The park is open 24 hours in general. This route uses SR 180 to Roads End; winter access closes November 13, 2026.",
                access_source_url=SEKI_CLOSURE,
                blocking_code=(
                    "cedar_grove_winter_road_closure"
                    if CEDAR_GROVE_CLOSURE <= visit_date < date(2027, 4, 1)
                    else "cedar_grove_reopening_unverified"
                    if visit_date >= date(2027, 4, 1)
                    else None
                ),
                blocking_message="Official access to Roads End is not confirmed for this visit date after the November 13 winter closure.",
            )
            if place_points.get(stop) == GRANT_GROVE_PARKING:
                in_reviewed_season = date(2026, 10, 13) <= visit_date <= date(2027, 1, 3)
                row.update(
                    source_url=GRANT_GROVE_HOURS,
                    access_source_url=GRANT_GROVE_ROADS,
                    opens=540 if in_reviewed_season else None,
                    closes=990 if in_reviewed_season else None,
                    transfer_minutes_each_way=5,
                    blocking_code=None if in_reviewed_season else "grant_grove_hours_unconfirmed",
                    blocking_message=None
                    if in_reviewed_season
                    else "Grant Grove visitor center hours for this date are unconfirmed.",
                    scope="Kings Canyon Visitor Center in Grant Grove Village. Published fall hours October 13–January 3: 09:00–16:30. Park trails have separate access rules.",
                )
        elif stop == "point_lobos_state_natural_reserve":
            row.update(
                opens=480,
                closes=1020,
                last_entry=990,
                scope="Day-use hours at review: 08:00–17:00, last entry 16:30. Seasonal hours may change.",
            )
        elif stop == "stearns_wharf":
            row.update(
                opens=360,
                closes=None,
                access_source_url="https://santabarbaraca.gov/things-do/waterfront/parking-services/self-pay-parking-system",
                scope="Outdoor wharf; merchant hours vary. Garden Street lot closes 02:00–06:00. The window starts when parking reopens.",
                transfer_minutes_each_way=12,
            )
        elif stop == "griffith_observatory":
            weekday = visit_date.weekday()
            row.update(
                opens=None if weekday == 0 else 720 if weekday <= 4 else 600,
                closes=None if weekday == 0 else 1320,
                blocking_code="griffith_observatory_closed_monday" if weekday == 0 else None,
                blocking_message="The Griffith Observatory building is closed on Mondays.",
                scope="Building: closed Monday; Tue–Fri 12:00–22:00; Sat–Sun 10:00–22:00. Allow time from Greek Theatre parking for DASH or walking.",
                transfer_minutes_each_way=45,
            )
        rows[stop] = row
    return rows
