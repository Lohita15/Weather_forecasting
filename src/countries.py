"""Country-name standardisation (the raw file mixes languages) and continent mapping."""
import pycountry_convert as pcc

# raw label -> canonical English name
FIX = {
    "Bélgica": "Belgium", "Estonie": "Estonia", "Inde": "India", "Jemen": "Yemen",
    "Komoren": "Comoros", "Letonia": "Latvia", "Malásia": "Malaysia", "Marrocos": "Morocco",
    "Mexique": "Mexico", "Polônia": "Poland", "Польша": "Poland", "Saudi Arabien": "Saudi Arabia",
    "Südkorea": "South Korea", "Turkménistan": "Turkmenistan", "Турция": "Turkey",
    "火鸡": "Turkey", "Гватемала": "Guatemala", "كولومبيا": "Colombia",
    "Saint-Vincent-et-les-Grenadines": "Saint Vincent and the Grenadines",
    "USA United States of America": "United States of America",
    "Kyrghyzstan": "Kyrgyzstan", "Macedonia": "North Macedonia", "Swaziland": "Eswatini",
    "Fiji Islands": "Fiji", "Seychelles Islands": "Seychelles", "Brunei Darussalam": "Brunei",
    "Lao People's Democratic Republic": "Laos", "Cape Verde": "Cabo Verde",
    "Czech Republic": "Czechia", "Democratic Republic of Congo": "DR Congo",
    "Congo": "Congo (Republic)", "Cote d'Ivoire": "Ivory Coast", "Micronesia": "Micronesia",
}
# countries pycountry_convert cannot resolve by name
MANUAL_CONTINENT = {
    "Kosovo": "Europe", "Vatican City": "Europe", "North Macedonia": "Europe", "Turkey": "Asia",
    "Timor-Leste": "Asia", "Micronesia": "Oceania", "Congo (Republic)": "Africa",
    "DR Congo": "Africa", "Ivory Coast": "Africa", "Eswatini": "Africa", "Cabo Verde": "Africa",
    "Laos": "Asia", "Brunei": "Asia", "Czechia": "Europe", "Fiji": "Oceania",
    "Seychelles": "Africa", "Russia": "Europe", "United States of America": "North America",
    "Bahamas": "North America", "Antigua and Barbuda": "North America",
    "Saint Kitts and Nevis": "North America", "Saint Lucia": "North America",
    "Saint Vincent and the Grenadines": "North America", "Trinidad and Tobago": "North America",
    "Dominica": "North America", "Grenada": "North America", "Barbados": "North America",
    "Iran": "Asia", "Syria": "Asia", "North Korea": "Asia", "South Korea": "Asia",
    "Vietnam": "Asia", "Bolivia": "South America", "Venezuela": "South America",
    "Tanzania": "Africa", "Moldova": "Europe", "Gambia": "Africa", "Sao Tome and Principe": "Africa",
}


def standardise(name: str) -> str:
    return FIX.get(name, name)


def continent(name: str) -> str:
    if name in MANUAL_CONTINENT:
        return MANUAL_CONTINENT[name]
    try:
        code = pcc.country_alpha2_to_continent_code(pcc.country_name_to_country_alpha2(name))
        return {"AF": "Africa", "AS": "Asia", "EU": "Europe", "NA": "North America",
                "SA": "South America", "OC": "Oceania", "AN": "Antarctica"}[code]
    except Exception:
        return "Unknown"
