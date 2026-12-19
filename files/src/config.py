"""
Configuration for the URA VAT taxpayer behaviour workflow.
"""
from pathlib import Path

PROJECT_DIR = Path.cwd()
DATA_PATH = PROJECT_DIR / "VAT_panel_beta_v1.dta"  
OUTPUT_DIR = PROJECT_DIR / "outputs"
ID_COL = "c_tin"
YEAR_COL = "c_return_period_year"
MONTH_COL = "c_return_period_month"
LATEST_COL = "c_latest_return"
AMEND_COL = "c_is_amendedre"

FINANCIAL_FEATURES = [
    "secH_tot_output", "secH_tot_input", "secH_less_offset",
    "secH_vat_payable", "secH_vat_paid", "secH_vat_due",
    "secF_itc_allowd", "secC_amount_std_rs", "secC_vat_std_rs",
    "secC_amount_zr_sales_exp", "secC_amount_zr_sales_loc",
    "secD_amount_std_rp_loc", "secD_vat_std_rp_loc",
    "secD_amount_std_rp_imp", "secD_vat_std_rp_imp",
]
RANDOM_STATE = 42
K_VALUES = range(2, 7)
MAX_ALTERNATIVE_SAMPLE = 12000
