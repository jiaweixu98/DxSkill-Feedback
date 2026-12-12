"""Fixed laboratory and imaging prices from the DxSkill cost analysis (USD)."""

import re


def norm(value):
    return re.sub(r"[^a-z0-9]", "", value.lower())


# CMS Clinical Laboratory Fee Schedule, 2026 Q1.
RATES = {
    "80048": 8.46,
    "80051": 7.01,
    "80053": 10.56,
    "80074": 47.63,
    "80076": 8.17,
    "81001": 3.17,
    "82010": 8.17,
    "82040": 4.95,
    "82105": 16.77,
    "82140": 14.57,
    "82150": 6.48,
    "82247": 5.02,
    "82248": 5.02,
    "82274": 15.92,
    "82310": 5.16,
    "82374": 4.88,
    "82378": 18.96,
    "82435": 4.6,
    "82550": 6.51,
    "82553": 11.55,
    "82565": 5.12,
    "82607": 15.08,
    "82652": 38.5,
    "82728": 13.63,
    "82746": 14.7,
    "82803": 26.07,
    "82947": 3.93,
    "82977": 7.2,
    "83010": 12.58,
    "83036": 9.71,
    "83605": 11.57,
    "83615": 6.04,
    "83690": 6.89,
    "83735": 6.7,
    "83880": 39.26,
    "83970": 41.28,
    "84075": 5.18,
    "84100": 4.74,
    "84132": 4.76,
    "84145": 27.22,
    "84155": 3.67,
    "84165": 10.74,
    "84166": 17.83,
    "84295": 4.81,
    "84436": 6.87,
    "84439": 9.02,
    "84443": 16.8,
    "84450": 5.18,
    "84460": 5.3,
    "84480": 14.18,
    "84484": 12.47,
    "84520": 3.95,
    "84550": 4.52,
    "84702": 15.05,
    "85002": 4.82,
    "85004": 6.47,
    "85014": 2.37,
    "85018": 2.37,
    "85025": 7.77,
    "85048": 2.54,
    "85049": 4.48,
    "85379": 10.18,
    "85384": 9.72,
    "85610": 4.29,
    "85652": 2.7,
    "85730": 6.01,
    "86038": 12.09,
    "86140": 5.18,
    "86141": 12.95,
    "86225": 13.74,
    "86301": 20.81,
    "86592": 4.27,
    "86644": 14.39,
    "86645": 16.85,
    "86704": 12.05,
    "86705": 11.77,
    "86706": 10.74,
    "86708": 12.39,
    "86803": 14.27,
    "87040": 10.32,
    "87086": 8.07,
    "87324": 11.98,
    "87340": 10.33,
    "87389": 24.08,
    "87493": 37.27,
    "87517": 42.84,
    "87522": 42.84,
    "87536": 85.1,
}

MAP = {}


def add(code, aliases):
    for a in aliases.split("|"):
        MAP[norm(a)] = code.split("+")


add("85025", "CBC|complete blood count")
add("80048", "BMP|basic metabolic panel")
add("80053", "CMP|comprehensive metabolic panel|chemistry panel")
add("80076", "LFTs|LFT|hepatic panel|liver panel|liver function tests|liver function test lft")
add("80051", "electrolytes")
add("83690", "lipase|lipase serum|serum lipase|lipase ascites|lipase pleural|lipase body fluid")
add("82150", "amylase|amylase serum|serum amylase")
add("86140", "CRP|C-reactive protein|C reactive protein crp|creactive protein")
add("86141", "high sensitivity CRP|hsCRP")
add("85048", "WBC|white blood cell count|white blood cells")
add("84520", "BUN|urea nitrogen")
add("82565", "creatinine|Cr")
add("84450", "AST|aspartate aminotransferase|asparate aminotransferase|asparate aminotransferase ast")
add("84460", "ALT|alanine aminotransferase|alanine aminotransferase alt")
add("82247", "bilirubin|total bilirubin|bilirubin total|Tbili|T.bili|TB")
add("82248", "direct bilirubin|bilirubin direct|DBili")
add("82947", "glucose|fasting glucose")
add("83605", "lactate|lactic acid")
add("81001", "urinalysis|UA")
add("84075", "ALP|alkaline phosphatase|Alk Phos|AP")
add("85610", "INR|PT|PT/INR")
add("85730", "PTT|aPTT")
add("85610+85730", "Coagulation panel")
add("82040", "albumin|Alb")
add("84132", "potassium|K|K+")
add("84295", "sodium|Na")
add("82310", "calcium")
add("83735", "magnesium|Mg")
add("82374", "bicarbonate|bicarb|HCO3")
add("82435", "chloride|Cl")
add("84100", "phosphorus|phosphate|P|PO4")
add("85014", "Hct|hematocrit")
add("85018", "hemoglobin|Hgb|Hb")
add("85049", "platelets|Plt|large platelets")
add("85004", "neutrophils|ANC|absolute neutrophil count")
add("85002", "eosinophils|absolute eosinophil count")
add("83036", "HbA1c|hemoglobin A1c|A1c")
add("83880", "BNP|NT-proBNP|ProBNP")
add("85379", "D-dimer")
add("84484", "troponin|troponin I|Trop I|Trop")
add("84145", "procalcitonin|PCT")
add("87040", "blood culture|blood cultures|blood culture routine")
add("87086", "urine culture|urinary cultures|UCx|reflex urine culture")
add("81001+87086", "urinalysis culture")
add("85652", "ESR|erythrocyte sedimentation rate|erythrocyte sedimentation rate esr")
add("83615", "LDH")
add("82553", "CK-MB")
add("82550", "CK|CPK|creatine phosphokinase")
add("84443", "TSH|thyroid-stimulating hormone")
add("84439", "free T4")
add("84436", "T4")
add("84480", "T3")
add("84155", "total protein")
add("82977", "GGT")
add("82728", "ferritin")
add("82746", "folate")
add("82607", "B12|vitamin B12|serum B12")
add("83010", "haptoglobin")
add("82140", "ammonia")
add("83970", "PTH")
add("82652", "1,25-dihydroxyvitamin D")
add("84550", "uric acid")
add("82010", "beta-hydroxybutyrate|ketones|ketone")
add("84702", "beta-hCG")
add("82803", "ABG|VBG|arterial blood gas|pH|pCO2")
add("85384", "fibrinogen|fibrinogen functional")
add("87340", "HBsAg|Hepatitis B surface antigen")
add("86706", "anti-HBs|HBs-Ab|Hepatitis B surface antibody")
add("86704", "HBcAb|HBc-Ab|Hepatitis B core antibody")
add("86705", "HBcAb IgM|Hepatitis B core antibody IgM")
add("86803", "HCV|anti-HCV|HCVAb|HCV-Ab|Hepatitis C antibody")
add("87522", "HCV RNA|Hepatitis C RNA|Hepatitis C PCR")
add("87517", "HBV DNA")
add("86708", "HAVAb|HAV-Ab|Hepatitis A antibody|Hepatitis A IgG antibody|HAV IgG")
add("80074", "hepatitis panel|viral hepatitis panel")
add("87389", "HIV|HIV test")
add("87536", "HIV RNA")
# Unspecified EBV target and anti-GBM assay left unpriced.

add("86645", "CMV IgM")
add("86644", "CMV IgG")

add("86038", "ANA")
add("86225", "anti-dsDNA")
add("86592", "RPR|VDRL")
add("82274", "fecal occult blood|fecal occult blood test")
add(
    "87324",
    "CDiff|C.diff|C.diff toxin|Stool for C. difficile|Stool C. difficile|Stool C. Diff|Stool for C. Diff|Stool for C. difficile toxin|Stool C. difficile toxin|Stool for C. diff toxin|stool for clostridium difficile toxin|stool for clostridioides difficile toxin|clostridioides difficile toxin|c difficile toxin antigen assay|C. difficile toxin|Stool for C. difficile antigen",
)
add("87493", "c difficile pcr|stool C. difficile PCR|stool for c difficile gene")
add("84165", "SPEP")
add("84166", "UPEP")
add("82105", "AFP")
add("86301", "CA 19-9")
add("82378", "CEA")
# Panel-component overlap removed within each order; repeated orders retained in primary analysis.
COMPONENTS = {
    "85025": {"85048", "85014", "85018", "85049", "85004", "85002"},
    "80048": {"82310", "82374", "82435", "82565", "82947", "84132", "84295", "84520", "80051"},
    "80076": {"82040", "82247", "82248", "84075", "84155", "84450", "84460"},
    "80051": {"82374", "82435", "84132", "84295"},
}
COMPONENTS["80053"] = COMPONENTS["80048"] | {
    "80048",
    "82040",
    "82247",
    "84075",
    "84155",
    "84450",
    "84460",
}


def reduce_codes(codes):
    codes = set(codes)
    for panel in sorted(codes):
        if panel in codes:
            codes -= COMPONENTS.get(panel, set())
    # CMP and hepatic panel share components; retain CMP plus direct bilirubin rather than two panels.
    if "80053" in codes and "80076" in codes:
        codes.remove("80076")
        codes.add("82248")
    return codes


def image_price(region, modality):
    m = norm(modality)
    r = norm(region)
    if m in ["hida"]:
        return ("HIDA", 400, 400)
    if m in ["pet"]:
        return ("PET/CT", 1400, 1400)
    if m in ["echocardiogram"]:
        return ("Echo", 525, 525)
    if m in ["mrcp"]:
        return ("MRCP", 470, 725)
    if m in ["ultrasound", "us", "ultrasonography"]:
        return (
            "US-pelvis" if r == "pelvis" else "US",
            300 if r == "pelvis" else 175,
            300 if r == "pelvis" else 175,
        )
    if m in ["radiograph", "cxr", "xray"]:
        return ("X-ray", 80, 80)
    if m.startswith("ct") or m == "noncontrastct":
        if "angio" in m or m == "cta":
            return ("CTA", 600, 600)
        combined = ("pelvis" in r and "abdom" in r) or "abdomenandpelvis" in m
        lo = 550 if combined else 325
        hi = 795 if combined else 550
        if "without" in m or m == "noncontrastct":
            hi = lo
        elif "withcontrast" in m:
            lo = hi = 725 if combined else 500
        return ("CT-abdomen-pelvis" if combined else "CT", lo, hi)
    if m == "mri":
        return ("MRI", 345, 595)
    return None
