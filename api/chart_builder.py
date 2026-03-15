"""
Chart Builder — Phase 9 Visualisations
Natural Hazards Insurance Advisor

Generates chart data payloads from tool results.
The orchestrator calls these after receiving tool results,
and emits {"type": "chart", ...} events into the ndjson stream.
The advisor.html UI renders them inline using Chart.js.

Chart types produced:
  • radar       — multi-hazard risk profile (all 4 scores on one chart)
  • bar         — flood/storm/EQ score vs national avg
  • timeline    — disaster declarations over time
  • donut       — flood zone breakdown (SFHA vs non-SFHA)
  • heatmap     — storm event frequency by month/type (horizontal bar)
  • gauge        — single risk score as a semicircular gauge
  • comparison  — NFIP vs private flood: coverage table + bar

Usage:
    from chart_builder import ChartBuilder
    cb = ChartBuilder()
    chart_event = cb.risk_radar(flood=72, earthquake=45, wildfire=30, wind=68)
    # yields: {"type": "chart", "chart_type": "radar", "data": {...}, "title": "..."}
"""

from __future__ import annotations
import math
from typing import Optional


# ── COLOUR PALETTE (matches UI dark theme) ───────────────────
TEAL        = "rgb(14, 154, 167)"
TEAL_A      = "rgba(14, 154, 167, 0.25)"
NAVY        = "rgb(13, 27, 42)"
RED         = "rgb(220, 53, 69)"
RED_A       = "rgba(220, 53, 69, 0.20)"
AMBER       = "rgb(255, 193, 7)"
AMBER_A     = "rgba(255, 193, 7, 0.20)"
GREEN       = "rgb(40, 167, 69)"
GREEN_A     = "rgba(40, 167, 69, 0.20)"
BLUE        = "rgb(13, 110, 253)"
BLUE_A      = "rgba(13, 110, 253, 0.25)"
GRAY        = "rgb(108, 117, 125)"
GRAY_A      = "rgba(108, 117, 125, 0.15)"
WHITE       = "rgb(248, 249, 250)"
WHITE_DIM   = "rgba(248, 249, 250, 0.65)"

# Score → colour
def _score_color(score: float, alpha: float = 1.0) -> str:
    if score >= 75: r, g, b = 220, 53,  69   # red — very high
    elif score >= 50: r, g, b = 255, 193, 7  # amber — high
    elif score >= 25: r, g, b = 255, 153, 0  # orange — medium
    else: r, g, b = 40, 167, 69              # green — low
    return f"rgba({r},{g},{b},{alpha})"


def _score_label(score: float) -> str:
    if score >= 80: return "Very High"
    if score >= 60: return "High"
    if score >= 40: return "Moderate"
    if score >= 20: return "Low"
    return "Very Low"


class ChartBuilder:

    # ── RADAR: multi-hazard risk profile ─────────────────────
    def risk_radar(self,
                   flood: float = 0, earthquake: float = 0,
                   wildfire: float = 0, wind: float = 0,
                   location_label: str = "Your Location") -> dict:
        """
        Radar chart showing all four hazard scores simultaneously.
        Scores are 0-100 percentile. National average baseline shown at 50.
        """
        scores = [flood, earthquake, wildfire, wind]
        # Close the polygon
        scores_closed = scores + [scores[0]]
        avg_closed = [50, 50, 50, 50, 50]

        return {
            "type": "chart",
            "chart_id": f"radar_{id(self)}",
            "chart_type": "radar",
            "title": f"Multi-Hazard Risk Profile — {location_label}",
            "subtitle": "Percentile vs. all US counties (50 = national average)",
            "data": {
                "labels": ["Flood", "Earthquake", "Wildfire", "Wind"],
                "datasets": [
                    {
                        "label": location_label,
                        "data": scores,
                        "backgroundColor": TEAL_A,
                        "borderColor": TEAL,
                        "borderWidth": 2,
                        "pointBackgroundColor": [_score_color(s) for s in scores],
                        "pointRadius": 5,
                    },
                    {
                        "label": "National Average",
                        "data": [50, 50, 50, 50],
                        "backgroundColor": GRAY_A,
                        "borderColor": GRAY,
                        "borderWidth": 1,
                        "borderDash": [5, 5],
                        "pointRadius": 0,
                    },
                ],
            },
            "options": {
                "scales": {
                    "r": {
                        "min": 0, "max": 100,
                        "ticks": {"stepSize": 25, "color": WHITE_DIM},
                        "pointLabels": {"color": WHITE, "font": {"size": 13}},
                        "grid": {"color": "rgba(255,255,255,0.1)"},
                        "angleLines": {"color": "rgba(255,255,255,0.1)"},
                    }
                },
                "plugins": {
                    "legend": {"labels": {"color": WHITE}},
                    "tooltip": {
                        "callbacks": {
                            "label": "__score_tooltip__"  # handled in UI
                        }
                    }
                },
            },
            "score_labels": {
                "Flood":      _score_label(flood),
                "Earthquake": _score_label(earthquake),
                "Wildfire":   _score_label(wildfire),
                "Wind":       _score_label(wind),
            },
        }

    # ── BAR: single hazard score vs national distribution ────
    def hazard_score_bar(self,
                          hazard: str,
                          score: float,
                          national_avg: float = 50,
                          location_label: str = "Your Location",
                          extra_stats: dict = None) -> dict:
        """
        Horizontal bar showing score vs national average and thresholds.
        """
        thresholds = [
            {"value": 20,  "label": "Low / Very Low",  "color": GREEN},
            {"value": 40,  "label": "Moderate",         "color": AMBER},
            {"value": 60,  "label": "High",              "color": AMBER},
            {"value": 80,  "label": "Very High",         "color": RED},
        ]

        return {
            "type": "chart",
            "chart_id": f"bar_{hazard}",
            "chart_type": "horizontal_gauge",
            "title": f"{hazard.title()} Risk Score — {location_label}",
            "subtitle": f"{score:.0f}th percentile nationally · {_score_label(score)}",
            "score": score,
            "score_label": _score_label(score),
            "score_color": _score_color(score),
            "national_avg": national_avg,
            "thresholds": thresholds,
            "extra_stats": extra_stats or {},
        }

    # ── DISASTER TIMELINE: federal declarations over years ───
    def disaster_timeline(self,
                           declarations: list[dict],
                           county_label: str = "This County",
                           years: int = 20) -> dict:
        """
        Bar chart: federal disaster declarations per year, coloured by incident type.
        """
        from collections import defaultdict

        # Group by year and incident type
        year_type: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        incident_types = set()

        for d in declarations:
            date_str = (d.get("date") or d.get("declaration_date") or "")[:4]
            itype = d.get("type") or d.get("incident_type") or "Other"
            try:
                year = int(date_str)
                year_type[year][itype] += 1
                incident_types.add(itype)
            except ValueError:
                continue

        if not year_type:
            return None

        current_year = max(year_type.keys())
        start_year = current_year - years + 1
        all_years = list(range(start_year, current_year + 1))

        # Colour map for common incident types
        type_colors = {
            "Flood":          BLUE,
            "Hurricane":      TEAL,
            "Severe Storm":   AMBER,
            "Tornado":        RED,
            "Fire":           "rgb(255,99,71)",
            "Earthquake":     "rgb(128,0,128)",
            "Winter Storm":   "rgb(173,216,230)",
            "Drought":        "rgb(210,180,140)",
            "Other":          GRAY,
        }

        incident_types = sorted(incident_types)
        datasets = []
        for itype in incident_types:
            color = type_colors.get(itype, GRAY)
            datasets.append({
                "label": itype,
                "data": [year_type[y].get(itype, 0) for y in all_years],
                "backgroundColor": color,
                "borderColor": color,
                "borderWidth": 1,
            })

        total = sum(sum(v.values()) for v in year_type.values())
        return {
            "type": "chart",
            "chart_id": "disaster_timeline",
            "chart_type": "bar_stacked",
            "title": f"Federal Disaster Declarations — {county_label}",
            "subtitle": f"{total} declarations over {years} years",
            "data": {
                "labels": [str(y) for y in all_years],
                "datasets": datasets,
            },
            "options": {
                "scales": {
                    "x": {"stacked": True, "ticks": {"color": WHITE_DIM}, "grid": {"color": "rgba(255,255,255,0.07)"}},
                    "y": {"stacked": True, "ticks": {"color": WHITE_DIM, "stepSize": 1}, "grid": {"color": "rgba(255,255,255,0.07)"}},
                },
                "plugins": {
                    "legend": {"labels": {"color": WHITE}},
                },
            },
        }

    # ── DONUT: flood zone breakdown ──────────────────────────
    def flood_zone_donut(self,
                          zones_present: list[dict],
                          county_label: str = "This County") -> dict:
        """
        Donut chart showing breakdown of NFIP claims by flood zone.
        """
        if not zones_present:
            return None

        zone_colors = {
            "AE": RED, "A": RED, "AO": RED, "AH": RED,
            "VE": "rgb(180,0,200)", "V": "rgb(180,0,200)",
            "X": GREEN, "B": AMBER, "C": AMBER, "D": GRAY,
        }

        labels, data, colors = [], [], []
        for z in zones_present[:8]:
            zone = z.get("zone", "?")
            cnt  = z.get("claim_count", 0)
            labels.append(f"Zone {zone}")
            data.append(cnt)
            colors.append(zone_colors.get(zone, GRAY))

        total = sum(data)
        return {
            "type": "chart",
            "chart_id": "flood_zone_donut",
            "chart_type": "doughnut",
            "title": f"Flood Zone Breakdown — {county_label}",
            "subtitle": f"Based on {total:,} NFIP claims by zone",
            "data": {
                "labels": labels,
                "datasets": [{
                    "data": data,
                    "backgroundColor": colors,
                    "borderColor": NAVY,
                    "borderWidth": 2,
                }],
            },
            "options": {
                "cutout": "60%",
                "plugins": {
                    "legend": {"position": "right", "labels": {"color": WHITE}},
                },
            },
            "center_text": f"{total:,}\nclaims",
        }

    # ── STORM FREQUENCY: top event types ─────────────────────
    def storm_frequency_bar(self,
                             by_type: dict[str, int],
                             location_label: str = "This Area") -> dict:
        """
        Horizontal bar chart: storm event frequency by type.
        """
        if not by_type:
            return None

        sorted_types = sorted(by_type.items(), key=lambda x: -x[1])[:10]
        labels  = [t[0] for t in sorted_types]
        values  = [t[1] for t in sorted_types]
        total   = sum(by_type.values())

        type_colors = {
            "Flood":        BLUE, "Flash Flood": BLUE,
            "Tornado":      RED,
            "Hurricane":    TEAL,
            "Severe Storm": AMBER,
            "Hail":         "rgb(173,216,230)",
            "Fire":         "rgb(255,99,71)",
            "Winter Storm": "rgb(200,220,240)",
            "Wind":         "rgb(144,238,144)",
        }
        colors = [type_colors.get(lbl, GRAY) for lbl in labels]

        return {
            "type": "chart",
            "chart_id": "storm_frequency",
            "chart_type": "bar_horizontal",
            "title": f"Storm Events by Type — {location_label}",
            "subtitle": f"{total:,} total events",
            "data": {
                "labels": labels,
                "datasets": [{
                    "label": "Events",
                    "data": values,
                    "backgroundColor": colors,
                    "borderColor": colors,
                    "borderWidth": 1,
                }],
            },
            "options": {
                "indexAxis": "y",
                "scales": {
                    "x": {"ticks": {"color": WHITE_DIM}, "grid": {"color": "rgba(255,255,255,0.07)"}},
                    "y": {"ticks": {"color": WHITE}, "grid": {"display": False}},
                },
                "plugins": {
                    "legend": {"display": False},
                },
            },
        }

    # ── COVERAGE COMPARISON: NFIP vs private flood ───────────
    def nfip_vs_private_comparison(self,
                                    home_value: float = 350000,
                                    location_label: str = "Your Property") -> dict:
        """
        Bar chart comparing NFIP and private flood coverage features.
        Rendered as a visual comparison table in the UI.
        """
        nfip_building = min(250000, home_value)
        gap = max(0, home_value - 250000)

        features = [
            {"feature": "Building Coverage Limit",
             "nfip": f"${nfip_building:,.0f}",
             "private": f"Up to ${home_value:,.0f}+",
             "nfip_pct": min(100, nfip_building / home_value * 100) if home_value else 100,
             "private_pct": 100},
            {"feature": "Contents Limit",
             "nfip": "$100,000",
             "private": "$200,000+",
             "nfip_pct": 50, "private_pct": 100},
            {"feature": "Loss of Use / ALE",
             "nfip": "❌ Not covered",
             "private": "✅ Typically included",
             "nfip_pct": 0, "private_pct": 100},
            {"feature": "Basement Contents",
             "nfip": "❌ Not covered",
             "private": "✅ Often covered",
             "nfip_pct": 0, "private_pct": 100},
            {"feature": "Waiting Period",
             "nfip": "30 days",
             "private": "Often 10-14 days",
             "nfip_pct": 40, "private_pct": 80},
            {"feature": "Detached Structures",
             "nfip": "10% of building limit",
             "private": "Up to Coverage B limit",
             "nfip_pct": 30, "private_pct": 80},
        ]

        return {
            "type": "chart",
            "chart_id": "nfip_vs_private",
            "chart_type": "coverage_comparison",
            "title": f"NFIP vs Private Flood Insurance — {location_label}",
            "subtitle": f"Home value: ${home_value:,.0f} · NFIP gap: ${gap:,.0f}",
            "features": features,
            "home_value": home_value,
            "nfip_max": 250000,
            "coverage_gap": gap,
            "data": {
                "labels": [f["feature"] for f in features],
                "datasets": [
                    {
                        "label": "NFIP",
                        "data": [f["nfip_pct"] for f in features],
                        "backgroundColor": BLUE_A,
                        "borderColor": BLUE,
                        "borderWidth": 2,
                    },
                    {
                        "label": "Private Flood (typical)",
                        "data": [f["private_pct"] for f in features],
                        "backgroundColor": TEAL_A,
                        "borderColor": TEAL,
                        "borderWidth": 2,
                    },
                ],
            },
            "options": {
                "indexAxis": "y",
                "scales": {
                    "x": {"max": 100, "ticks": {"color": WHITE_DIM, "callback": "__pct_fmt__"}, "grid": {"color": "rgba(255,255,255,0.07)"}},
                    "y": {"ticks": {"color": WHITE}, "grid": {"display": False}},
                },
                "plugins": {"legend": {"labels": {"color": WHITE}}},
            },
        }

    # ── PREMIUM TREND: year-over-year NFIP costs ─────────────
    def premium_trend_line(self,
                            zip_stats_by_year: list[dict],
                            location_label: str = "Your Area") -> dict:
        """
        Line chart of average NFIP premium over time.
        """
        if not zip_stats_by_year:
            return None

        sorted_data = sorted(zip_stats_by_year, key=lambda x: x.get("report_year", 0))
        years     = [str(d["report_year"]) for d in sorted_data]
        premiums  = [float(d.get("avg_annual_premium") or 0) for d in sorted_data]
        policies  = [int(d.get("policies_in_force") or 0) for d in sorted_data]

        return {
            "type": "chart",
            "chart_id": "premium_trend",
            "chart_type": "line",
            "title": f"Avg NFIP Premium Trend — {location_label}",
            "subtitle": "Average annual NFIP premium by year",
            "data": {
                "labels": years,
                "datasets": [
                    {
                        "label": "Avg Annual Premium ($)",
                        "data": premiums,
                        "borderColor": TEAL,
                        "backgroundColor": TEAL_A,
                        "yAxisID": "y",
                        "tension": 0.3,
                        "fill": True,
                        "pointRadius": 4,
                    },
                    {
                        "label": "Policies in Force",
                        "data": policies,
                        "borderColor": AMBER,
                        "backgroundColor": "transparent",
                        "yAxisID": "y1",
                        "tension": 0.3,
                        "borderDash": [4, 4],
                        "pointRadius": 3,
                    },
                ],
            },
            "options": {
                "scales": {
                    "x": {"ticks": {"color": WHITE_DIM}, "grid": {"color": "rgba(255,255,255,0.07)"}},
                    "y":  {"position": "left",  "ticks": {"color": WHITE_DIM, "callback": "__dollar_fmt__"}, "grid": {"color": "rgba(255,255,255,0.07)"}},
                    "y1": {"position": "right", "ticks": {"color": AMBER},   "grid": {"display": False}},
                },
                "plugins": {"legend": {"labels": {"color": WHITE}}},
            },
        }

    # ── SMART DISPATCH: pick charts from tool results ─────────
    def charts_from_tool_result(self,
                                  tool_name: str,
                                  tool_result: dict,
                                  location_label: str = "") -> list[dict]:
        """
        Given a tool name and its result dict, return a list of
        chart event dicts to emit. Returns [] if no chart applies.
        """
        # Tool gateway wraps results as {"data": {...}, "ok": true} — unwrap
        if "data" in tool_result and isinstance(tool_result["data"], dict):
            result = tool_result["data"]
        else:
            result = tool_result

        charts = []

        if tool_name == "flood_risk_score":
            score = float(
                result.get("percentile") or
                result.get("score") or
                result.get("national_percentile") or
                result.get("composite_score") or 0
            )
            risk_label = (
                result.get("risk_label") or
                result.get("risk_level") or
                result.get("score_label") or ""
            )
            if score:
                charts.append(self.hazard_score_bar(
                    hazard="Flood", score=score,
                    location_label=location_label or result.get("county_fips", ""),
                    extra_stats={
                        "Avg Claims/Year": result.get("avg_claims_per_year"),
                        "Avg Payout":      result.get("avg_amount_paid"),
                        "Risk Level":      risk_label,
                        "Total Claims":    result.get("total_claims"),
                    }
                ))
            zones = result.get("zones_present")
            if zones:
                donut = self.flood_zone_donut(zones, location_label)
                if donut:
                    charts.append(donut)

        elif tool_name in ("query_storm_events", "storm_risk_score"):
            by_type = result.get("by_event_type") or result.get("events_by_type")
            if by_type:
                bar = self.storm_frequency_bar(by_type, location_label)
                if bar:
                    charts.append(bar)

        elif tool_name in ("query_earthquakes", "earthquake_risk_score"):
            score = float(result.get("percentile") or result.get("score") or result.get("national_percentile") or 0)
            if score:
                charts.append(self.hazard_score_bar(
                    hazard="Earthquake", score=score,
                    location_label=location_label,
                    extra_stats={
                        "Annual Freq (M2.5+)": result.get("annual_frequency") or result.get("annual_freq"),
                        "Max Magnitude":       result.get("max_magnitude"),
                        "Risk Level":          result.get("risk_label") or result.get("risk_level"),
                    }
                ))

        elif tool_name == "disaster_history":
            decls = result.get("most_recent") or result.get("declarations") or []
            by_type = result.get("by_incident_type")
            if decls or by_type:
                if by_type:
                    bar = self.storm_frequency_bar(by_type, f"Disaster Types — {location_label}")
                    if bar:
                        bar["title"] = f"Federal Disaster Declarations by Type — {location_label}"
                        charts.append(bar)
                timeline = self.disaster_timeline(decls, location_label)
                if timeline:
                    charts.append(timeline)

        return [c for c in charts if c is not None]

    def multi_hazard_radar(self,
                            tool_results: dict[str, dict],
                            location_label: str = "Your Location") -> Optional[dict]:
        """
        Build a radar chart once multiple hazard tool results are available.
        tool_results: {"flood_risk_score": {...}, "earthquake_risk_score": {...}, ...}
        """
        def _score(result: dict) -> float:
            if not result:
                return 0
            # Unwrap nested data key if present
            r = result.get("data", result) if isinstance(result.get("data"), dict) else result
            return float(
                r.get("percentile") or
                r.get("score") or
                r.get("national_percentile") or
                r.get("composite_score") or 0
            )

        flood_r     = tool_results.get("flood_risk_score", {})
        eq_r        = tool_results.get("earthquake_risk_score") or tool_results.get("query_earthquakes", {})
        wildfire_r  = tool_results.get("wildfire_risk_score", {})
        wind_r      = tool_results.get("wind_risk_score") or tool_results.get("query_storm_events", {})

        flood     = _score(flood_r)
        earthquake = _score(eq_r)
        wildfire   = _score(wildfire_r)
        wind       = _score(wind_r)

        if sum([flood, earthquake, wildfire, wind]) == 0:
            return None

        return self.risk_radar(
            flood=flood, earthquake=earthquake,
            wildfire=wildfire, wind=wind,
            location_label=location_label,
        )