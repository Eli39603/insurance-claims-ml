"""Shared data preparation code for the insurance claims project.

Same code as cell 3.1-a (prepare_data) in the notebook, so the notebook,
model.pkl and the test-day flow all use the same version.
"""
import numpy as np
import pandas as pd

RANDOM_STATE = 42

LEAKAGE_COLS = ['claim_count', 'at_fault', 'days_to_settlement', 'police_report_filed', 'current_premium']
ADMIN_COLS = ['customer_id_hash', 'agent_code']
TARGET = 'annual_claim_cost'

RAW_NUMERIC = ['region_density', 'winter_severity', 'driver_age', 'license_years', 'prior_claims_5y',
               'no_claims_years', 'violations_3y', 'vehicle_age', 'engine_hp', 'vehicle_value',
               'safety_features_count', 'has_telematics', 'annual_km_estimated',
               'pct_intercity', 'pct_night_driving']
RAW_CATEGORICAL = ['country', 'area_type', 'gender', 'marital_status', 'vehicle_type',
                   'usage_type', 'parking_type']

# new features (section 4)
MISSING_FLAGS = ['km_missing', 'prior_claims_missing']
AGE_FEATURES = ['age_young', 'age_young_sq', 'age_old', 'age_old_sq']
INTERACTION_FEATURES = ['value_x_us', 'value_x_age_young', 'hp_x_young', 'value_x_young_x_us',
                        'prior_x_value', 'prior_x_us', 'professional_x_value', 'delivery_x_value',
                        'commercial_x_km_missing']
HISTORY_FEATURES = ['new_driver']

NUMERIC_FEATURES = RAW_NUMERIC + MISSING_FLAGS + AGE_FEATURES + INTERACTION_FEATURES + HISTORY_FEATURES
CATEGORICAL_FEATURES = RAW_CATEGORICAL + ['age_group']

LICENSE_AGE = 16          # youngest licensing age among the countries (2.3-b3)
KM_PLACEHOLDER = 999999   # not a real value (2.3-b2)
KM_MAX_REAL = 120_000     # highest real value in the data (2.3-b2)
AGE_YOUNG_KNOT, AGE_OLD_KNOT = 30, 75     # the U is flat between 30 and 75 (2.3-h3, 3.4)
AGE_MIN, AGE_MAX = 18, 90                  # age range in our data (2.3-b1)
NEW_DRIVER_YEARS = 5                       # claim rate by license year (4-b)
GENDER_MAP = {'f': 'F', 'female': 'F', 'm': 'M', 'male': 'M'}
RANGE_CAPS = {'pct_intercity': (0, 100), 'pct_night_driving': (0, 100), 'safety_features_count': (0, 8),
              'winter_severity': (0, 10), 'annual_km_estimated': (0, KM_MAX_REAL),
              'vehicle_age': (0, 25), 'engine_hp': (0, 650), 'vehicle_value': (0, 700_000),
              'region_density': (0, 20_000), 'violations_3y': (0, 6), 'prior_claims_5y': (0, 6),
              'no_claims_years': (0, 30)}   # no dictionary maximum: the highest value in our data, so a typo cannot blow up a prediction
AGE_BINS = [0, 25, 30, 40, 50, 60, 70, 80, 200]   # split C from 2.4-a
AGE_LABELS = ['18-24', '25-29', '30-39', '40-49', '50-59', '60-69', '70-79', '80+']


def prepare_data(df):
    """Raw rows (same columns as dataset.csv, with or without the target) -> model features.
    Only row-by-row rules and fixed constants: nothing is learned from the data."""
    df = df.copy()

    # 1. every raw column must exist
    for col in RAW_NUMERIC + RAW_CATEGORICAL:
        if col not in df.columns:
            df[col] = np.nan

    # 2. numbers: remove thousands commas (2.3-c); anything that is not a number becomes NaN
    for col in RAW_NUMERIC:
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(',', '').str.strip(), errors='coerce')
    df[RAW_NUMERIC] = df[RAW_NUMERIC].replace([np.inf, -np.inf], np.nan)              # 'inf' is not a real value

    # 3. text: no spaces, lower case; country upper case; gender by an explicit map (2.3-i)
    for col in RAW_CATEGORICAL:
        df[col] = df[col].astype('string').str.strip().str.lower()
    df['country'] = df['country'].str.upper()
    df['gender'] = df['gender'].map(GENDER_MAP)          # any other spelling -> NaN
    df[RAW_CATEGORICAL] = df[RAW_CATEGORICAL].astype(object).where(df[RAW_CATEGORICAL].notna(), np.nan)

    # 4. impossible values -> NaN, or the nearest possible value
    df.loc[df['annual_km_estimated'] >= KM_PLACEHOLDER, 'annual_km_estimated'] = np.nan   # 2.3-b2
    df.loc[~df['has_telematics'].isin([0, 1]), 'has_telematics'] = np.nan                 # 2.3-b1
    for col, (lo, hi) in RANGE_CAPS.items():                                               # 2.3-b4
        df[col] = df[col].clip(lower=lo, upper=hi)
    df['driver_age'] = df['driver_age'].clip(lower=AGE_MIN, upper=AGE_MAX)                # data has only ages 18-90: no extrapolation; before the license rule
    max_license = (df['driver_age'] - LICENSE_AGE).clip(lower=0)                          # 2.3-b3
    df['license_years'] = df['license_years'].clip(lower=0, upper=max_license)
    df['no_claims_years'] = df['no_claims_years'].clip(upper=df['license_years'])         # 2.3-b4

    # 5. missingness flags, made before any filling (2.3-g)
    df['km_missing'] = df['annual_km_estimated'].isna().astype(int)
    df['prior_claims_missing'] = df['prior_claims_5y'].isna().astype(int)

    # 6. new features (table in section 4)
    age = df['driver_age']
    df['age_group'] = pd.cut(age, bins=AGE_BINS, labels=AGE_LABELS, right=False).astype(object)
    df['age_group'] = df['age_group'].where(df['age_group'].notna(), np.nan)

    # asymmetric age curve: two hinges
    df['age_young'] = (AGE_YOUNG_KNOT - age).clip(lower=0)
    df['age_old'] = (age - AGE_OLD_KNOT).clip(lower=0)
    df['age_young_sq'] = df['age_young'] ** 2
    df['age_old_sq'] = df['age_old'] ** 2

    # the slope of vehicle value is different in the US
    df['value_x_us'] = df['vehicle_value'] * (df['country'] == 'US').astype(int)

    # who the car value matters for: young drivers, drivers with past claims, work use
    young = (age < 25).astype(int)                       # the 18-24 age group
    us = (df['country'] == 'US').astype(int)
    prior = df['prior_claims_5y'].fillna(0)              # missing history is carried by prior_claims_missing
    df['value_x_age_young'] = df['vehicle_value'] * df['age_young']
    df['hp_x_young'] = df['engine_hp'] * young
    df['value_x_young_x_us'] = df['vehicle_value'] * young * us
    df['prior_x_value'] = prior * df['vehicle_value']
    df['prior_x_us'] = prior * us
    df['professional_x_value'] = (df['usage_type'] == 'professional').astype(int) * df['vehicle_value']
    df['delivery_x_value'] = (df['usage_type'] == 'delivery').astype(int) * df['vehicle_value']
    df['commercial_x_km_missing'] = df['usage_type'].isin(['delivery', 'professional']).astype(int) * df['km_missing']

    # new drivers (4-b)
    df['new_driver'] = (df['license_years'] < NEW_DRIVER_YEARS).astype(int)

    # 7. features only, always in the same order
    return df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
