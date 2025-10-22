import requests
import json

# ====== CONFIGURATION ======
BASE_URL = "https://api.ceda.ashoka.edu.in/v1/agmarknet"
API_KEY = "caa77520e9fe3cfd93021abb6428d6ea8cc11ce4e6ced5849ec2166235f407a6"  # Replace with your actual API key

HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
    "Accept": "application/json"
}


# ====== 1. GET COMMODITIES ======
def get_commodities():
    url = f"{BASE_URL}/commodities"
    response = requests.get(url, headers=HEADERS)
    if response.status_code == 200:
        data = response.json()
        print("✅ Commodities List:")
        for c in data.get("commodities", []):
            print(f"{c['id']}: {c['name']}")
        return data.get("commodities", [])
    else:
        print(f"❌ Failed to fetch commodities. Status {response.status_code}: {response.text}")
        return []


# ====== 2. GET GEOGRAPHIES (States & Districts) ======
def get_geographies():
    url = f"{BASE_URL}/geographies"
    response = requests.get(url, headers=HEADERS)
    if response.status_code == 200:
        data = response.json()
        print("\n✅ States and Districts:")
        for s in data.get("geographies", []):
            print(f"State {s['state_id']}: {s['state_name']}")
            for d in s.get("districts", []):
                print(f"   District {d['district_id']}: {d['district_name']}")
        return data.get("geographies", [])
    else:
        print(f"❌ Failed to fetch geographies. Status {response.status_code}: {response.text}")
        return []


# ====== 3. GET MARKETS FOR A GIVEN COMMODITY, STATE, DISTRICT ======
def get_markets(commodity_id, state_id, district_id):
    url = f"{BASE_URL}/markets"
    payload = {
        "commodity_id": commodity_id,
        "state_id": state_id,
        "district_id": district_id,
        "indicator": "price"
    }
    response = requests.post(url, headers=HEADERS, json=payload)
    if response.status_code == 200:
        data = response.json()
        print("\n Markets List:")
        for m in data.get("data", []):
            print(f"{m['market_id']}: {m['market_name']}")
        return data.get("data", [])
    else:
        print(f" Failerkets. Status {response.status_code}: {response.text}")
        return []
    #might hellp jsut testing
    #
    #
    #
    #


def get_prices(commodity_id, state_id, district_ids, market_ids, from_date, to_date):
    url = f"{BASE_URL}/prices"
    payload = {
        "commodity_id": commodity_id,
        "state_id": state_id,
        "district_id": district_ids,
        "market_id": market_ids,
        "from_date": from_date,
        "to_date": to_date
    }
    response = requests.post(url, headers=HEADERS, json=payload)
    if response.status_code == 200:
        data = response.json()
        print("\n✅ Price Data:")
        for rec in data.get("data", []):
            print(f"{rec['date']} - Modal Price: {rec['modal_price']}")
        return data.get("data", [])
    else:
        print(f"❌ Failed to fetch prices. Status {response.status_code}: {response.text}")
        return []


# ====== 5. GET QUANTITIES ======
def get_quantities(commodity_id, state_id, district_ids, market_ids, from_date, to_date):
    url = f"{BASE_URL}/quantities"
    payload = {
        "commodity_id": commodity_id,
        "state_id": state_id,
        "district_id": district_ids,
        "market_id": market_ids,
        "from_date": from_date,
        "to_date": to_date
    }
    response = requests.post(url, headers=HEADERS, json=payload)
    if response.status_code == 200:
        data = response.json()
        print("\n✅ Quantity Data:")
        for rec in data.get("data", []):
            print(f"{rec['date']} - Quantity: {rec['quantity']}")
        return data.get("data", [])
    else:
        print(f"❌ Failed to fetch quantities. Status {response.status_code}: {response.text}")
        return []


# ====== MAIN DEMO ======
if __name__ == "__main__":
    print("📦 Fetching Agmarknet Data from CEDA API...\n")

    # Step 1: Get commodities
    commodities = get_commodities()
    if not commodities:
        exit()

    # Example: Pick first commodity
    commodity_id = commodities[0]['id']

    # Step 2: Get states/districts
    geographies = get_geographies()
    state_id = geographies[0]['state_id']
    district_id = geographies[0]['districts'][0]['district_id']

    # Step 3: Get markets
    markets = get_markets(commodity_id, state_id, district_id)
    if not markets:
        exit()
    market_id = markets[0]['market_id']

    # Step 4: Get prices
    get_prices(commodity_id, state_id, [district_id], [market_id], "2025-01-01", "2025-10-01")

    # Step 5: Get quantities
    get_quantities(commodity_id, state_id, [district_id], [market_id], "2025-01-01", "2025-10-01")
