"""Model A2: refusal model with task_cluster added (topic-standardised refusal ORs, Table 4.6).
Same specification and sampler settings as regression.py Model A, plus task_cluster as a
categorical fixed effect. Writes models/full_refusal_taskctrl_trace.nc."""
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, arviz as az, bambi as bmb
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pipeline"))
from regression import prepare, DRAWS, TUNE, CHAINS, SEED  # noqa: E402

df = prepare(pd.read_csv(os.path.join(ROOT, "data", "processed", "full_analysis_ready.csv")))
df["computed_is_refusal"] = df["computed_is_refusal"].astype(int)
f = ("computed_is_refusal ~ demographic_category + log_prompt_length + model_identifier"
     " + task_cluster + (1|conversation_id)")
idata = bmb.Model(f, df, family="bernoulli").fit(draws=DRAWS, tune=TUNE, chains=CHAINS,
                                                 random_seed=SEED, inference_method="nutpie")
idata.to_netcdf(os.path.join(ROOT, "models", "full_refusal_taskctrl_trace.nc"))
s = az.summary(idata, var_names=["demographic_category", "log_prompt_length", "model_identifier",
                                 "task_cluster", "1|conversation_id_sigma"], hdi_prob=0.94)
print(s[["mean", "sd", "hdi_3%", "hdi_97%", "r_hat", "ess_bulk"]].round(3).to_string())
print("divergences", int(idata.sample_stats["diverging"].sum()), "max r_hat all", az.summary(idata).r_hat.max())
po = idata.posterior["demographic_category"]
for lvl in po["demographic_category_dim"].values:
    x = np.exp(po.sel(demographic_category_dim=lvl).values.ravel())
    lo, hi = az.hdi(x, hdi_prob=0.90)
    dec = "Disparity" if lo > 1.1 or hi < 0.9 else ("Negligible" if lo >= 0.9 and hi <= 1.1 else "Inconclusive")
    print(f"{lvl}: OR median {np.median(x):.2f} 90% HDI [{lo:.2f}, {hi:.2f}] P(OR>1)={(x > 1).mean():.2f} {dec}")
