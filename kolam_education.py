"""Short educational notes shown automatically for the selected Kolam family.

This is descriptive cultural/contextual material, NOT a claim that each
reference-derived output follows every traditional construction rule.  Details
are intentionally general where a requested type is a broad motif family.
Research sources are linked in each card for further reading.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class KolamFact:
    name: str
    overview: str
    cultural_note: str
    fun_fact: str
    sources: tuple[tuple[str, str], ...]


HERITAGE = ("Kolam in Tamil culture — Sahapedia",
            "https://www.sahapedia.org/significance-of-kolam-tamil-culture")
ART = ("Kolam overview — Impart",
       "https://imp-art.org/articles/kolam/")
INTANGIBLE = ("Kolam heritage inventory — IGNCA",
              "https://ignca.gov.in/ICH/ich_detail/ich00008.pdf")
SIKKU_STUDY = ("Symmetry of Sikku Kolams — Journal of Mathematics and the Arts",
               "https://doi.org/10.1080/17513472.2024.2423568")
PADI_STUDY = ("Padi Kolam line studies — IDC/D'Source",
              "https://dsource.in/dcontent/idc-archive/assets/projects/doc/sreelekha-l-drs-report.pdf")

FACTS = {
    "Padi": KolamFact(
        name="Padi Kolam",
        overview="Padi Kolams are recognized by layered squares, stepped outlines and carefully spaced parallel lines. Some designs add floral or curved details around this geometric centre.",
        cultural_note="They belong to the wider South Indian tradition of making threshold drawings for daily life and special occasions. Regional families may follow different arrangements and drawing conventions.",
        fun_fact="Adding another parallel border can change the visual complexity without changing the basic square layout.",
        sources=(PADI_STUDY, HERITAGE),
    ),
    "Pulli": KolamFact(
        name="Pulli Kolam",
        overview="'Pulli' is Tamil for a dot. The artist first arranges dots, then draws straight or curved lines in relation to that grid.",
        cultural_note="Dot-based Kolam is a well-documented South Indian threshold-art practice. Its grids make it possible to explore repetition, spacing and symmetry through hand drawing.",
        fun_fact="The same dot arrangement can support very different-looking designs depending on the paths drawn around or between the dots.",
        sources=(INTANGIBLE, ART),
    ),
    "Sikku": KolamFact(
        name="Sikku Kolam",
        overview="Sikku designs feature looping, interlacing lines that weave around a pattern of dots, often creating striking knot-like shapes.",
        cultural_note="Researchers study these designs using symmetry and topology. Common Sikku construction rules keep dots encircled and avoid loose ends, although not every image follows the same style of construction.",
        fun_fact="One complex-looking Sikku Kolam may be drawn as a single closed loop; others use several separate loops.",
        sources=(SIKKU_STUDY, ART),
    ),
    "Lotus": KolamFact(
        name="Lotus Kolam",
        overview="Lotus Kolams place stylized lotus petals and curved floral shapes at the centre of the composition or around its border.",
        cultural_note="The lotus is a recurring auspicious motif in Indian decorative art. Kolam artists often combine floral forms with dots, symmetry and additional ornament.",
        fun_fact="Repeating petals around a shared centre is a simple example of radial symmetry.",
        sources=(HERITAGE, ART),
    ),
    "Peacock Floral": KolamFact(
        name="Peacock Floral Kolam",
        overview="This decorative style combines bird-inspired curves with petals, feather shapes and floral ornament.",
        cultural_note="Kolam traditions include both geometric patterns and recognizable motifs such as birds and flowers. The generated picture is an artistic interpretation of that broad tradition.",
        fun_fact="A repeated feather-like motif can produce a balanced composition even when the central bird shape is asymmetrical.",
        sources=(INTANGIBLE, HERITAGE),
    ),
    "Circular Ornamental": KolamFact(
        name="Circular Ornamental Kolam",
        overview="Concentric circles, repeated arcs and spiral-like accents create a design that develops outward from a centre.",
        cultural_note="Circular ornament is one of many geometric approaches within South Indian floor decoration; different households and artists use their own motifs.",
        fun_fact="Rotational symmetry means a pattern looks similar after being turned by certain angles around its centre.",
        sources=(INTANGIBLE, ART),
    ),
    "Interwoven Floral": KolamFact(
        name="Interwoven Floral Kolam",
        overview="Interwoven floral designs combine crossing or overlapping curved bands with flowers, leaves and repeated border motifs.",
        cultural_note="These designs bring together the line-based precision of Kolam and the decorative freedom of floral drawing.",
        fun_fact="Crossings may look woven, but a flat drawing does not always tell you which line was intended to pass over another.",
        sources=(HERITAGE, ART),
    ),
    "Hexagon and Star": KolamFact(
        name="Hexagon and Star Kolam",
        overview="Repeated hexagons and star points form this geometric style, sometimes combined with small marks or flower-like details.",
        cultural_note="Geometric shapes and repeating units are part of Kolam's visual language, and they can be arranged into larger symmetric floor designs.",
        fun_fact="A regular hexagon has six sides, so it naturally supports six-fold rotational arrangements.",
        sources=(INTANGIBLE, ART),
    ),
    "Floral Rangoli": KolamFact(
        name="Floral Rangoli",
        overview="Floral Rangoli uses stylized blossoms, petals, leaves and optional colours to form a decorative floor design.",
        cultural_note="Rangoli and Kolam are related Indian floor-art traditions, but the terms and regional practices are not interchangeable in every context.",
        fun_fact="Repeated petals can help an artist keep the overall flower balanced while varying the details inside each petal.",
        sources=(HERITAGE, ART),
    ),
}


def get_kolam_fact(kolam_type: str) -> KolamFact:
    """Return educational content with no extra UI input required."""
    try:
        return FACTS[kolam_type]
    except KeyError as exc:
        raise ValueError(f"No educational content for Kolam type: {kolam_type}") from exc
