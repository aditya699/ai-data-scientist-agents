"""Downloads real orders and makes one table: a row per order, with only what was known when the
customer pressed "buy", plus the answer (late or not) and the moment that answer became known.
"""

import urllib.request
import zipfile

import duckdb
import pandas as pd

from app.config import DATA

URL = "https://www.kaggle.com/api/v1/datasets/download/olistbr/brazilian-ecommerce"
ORDERS = DATA / "orders.parquet"

# What the agents may use. Everything here is known at the moment of purchase.
COLUMNS = {
    "purchased_at": "timestamp of the order",
    "promised_days": "days between the purchase and the promised delivery date",
    "items": "number of items",
    "sellers": "number of different sellers in the order",
    "price": "total price in Brazilian reais",
    "freight": "total delivery fee in Brazilian reais",
    "payment_type": "text: credit_card, boleto (a bank slip), voucher or debit_card",
    "installments": "number of payment installments",
    "weight_g": "total weight in grams",
    "volume_cm3": "total volume in cubic centimetres",
    "category": "text: product category in English",
    "seller_id": "text: id of the seller of the most expensive item",
    "seller_state": "text: two-letter state of the seller",
    "customer_state": "text: two-letter state of the customer",
    "customer_zip3": "text: first three digits of the customer's postcode",
    "route": "text: seller_state>customer_state",
    "seller_lat": "latitude of the seller",
    "seller_lng": "longitude of the seller",
    "customer_lat": "latitude of the customer",
    "customer_lng": "longitude of the customer",
}

SQL = """
with place as (
    select geolocation_zip_code_prefix as zip, median(geolocation_lat) as lat,
           median(geolocation_lng) as lng
    from geolocation
    where geolocation_lat between -34 and 6 and geolocation_lng between -74 and -34
    group by 1
), basket as (
    select order_id, count(*) as items, count(distinct seller_id) as sellers,
           sum(price) as price, sum(freight_value) as freight,
           sum(product_weight_g::double) as weight_g,
           sum(product_length_cm::double * product_height_cm::double * product_width_cm::double)
               as volume_cm3,
           arg_max(seller_id, (price, order_item_id)) as seller_id,
           arg_max(coalesce(product_category_name_english, product_category_name, 'unknown'),
                   (price, order_item_id)) as category
    from order_items
    left join products using (product_id)
    left join categories using (product_category_name)
    group by 1
), payment as (
    select order_id, arg_max(payment_type, payment_value) as payment_type,
           max(payment_installments) as installments
    from order_payments group by 1
)
select o.order_id,
       o.order_purchase_timestamp as purchased_at,
       date_diff('day', o.order_purchase_timestamp::date, o.order_estimated_delivery_date::date)
           as promised_days,
       b.items, b.sellers, b.price, b.freight, p.payment_type, p.installments,
       b.weight_g, b.volume_cm3, b.category, b.seller_id, s.seller_state, c.customer_state,
       left(c.customer_zip_code_prefix, 3) as customer_zip3,
       s.seller_state || '>' || c.customer_state as route,
       sp.lat as seller_lat, sp.lng as seller_lng, cp.lat as customer_lat, cp.lng as customer_lng,
       -- Below this line: the future. features.py never shows these to an agent.
       o.order_delivered_customer_date as delivered_at,
       (o.order_delivered_customer_date::date > o.order_estimated_delivery_date::date)::int as late,
       -- "On time" is known on delivery. "Late" is known as soon as the promised day is over.
       least(o.order_delivered_customer_date,
             o.order_estimated_delivery_date::date + interval 1 day) as known_at
from orders o
join basket b using (order_id)
join customers c using (customer_id)
join sellers s on s.seller_id = b.seller_id
left join payment p using (order_id)
left join place sp on sp.zip = s.seller_zip_code_prefix
left join place cp on cp.zip = c.customer_zip_code_prefix
where o.order_status = 'delivered' and o.order_delivered_customer_date is not null
  -- The first months have only a few hundred orders, and the last days are cut off.
  and o.order_purchase_timestamp >= '2017-01-01' and o.order_purchase_timestamp < '2018-08-20'
order by purchased_at, order_id
"""


def download() -> None:
    target = DATA / "raw" / "olist.zip"
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading the Olist dataset (45 MB) from Kaggle...")
    part = target.with_suffix(".part")
    with urllib.request.urlopen(URL, timeout=60) as reply, part.open("wb") as file:
        while block := reply.read(1 << 20):
            file.write(block)
    part.replace(target)


def build() -> pd.DataFrame:
    download()
    raw = DATA / "raw"
    db = duckdb.connect()
    with zipfile.ZipFile(raw / "olist.zip") as archive:
        for name in archive.namelist():
            table = name.removeprefix("olist_").removesuffix(".csv").removesuffix("_dataset")
            table = "categories" if table.startswith("product_category") else table
            path = archive.extract(name, raw)
            # Postcodes start with zeros, so they must stay text.
            zips = [c for c in db.read_csv(path).columns if "zip_code" in c]
            db.read_csv(path, dtype=dict.fromkeys(zips, "VARCHAR")).create(table)
    db.sql(SQL).write_parquet(str(ORDERS))
    return load()


def load() -> pd.DataFrame:
    if not ORDERS.exists():
        return build()
    return duckdb.read_parquet(str(ORDERS)).df()
