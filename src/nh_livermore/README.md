# Livermore, NH (Grafton County `33009`, cousub `42820`)

Survey-grade digitization of the three private Livermore Legacy Trust parcels in Livermore, NH from Grafton County Registry of Deeds records.

## Source Documents Reviewed

| Doc No | Type | Recorded | Pages | Digitizable | Notes |
| --- | --- | --- | ---: | --- | --- |
| `17007` | PLAN | 2024-10-24 | 1 | **Yes** | HEB Engineers `2022-089`, Sheet V1.01, dated `2024-09-11`, Jacob Therriault LLS #1123. NAD83(2011) NH State Plane ftUS (`EPSG:6525`), combined factor `0.99990987`. |
| `4345-0744` | DEED | 2018-02-27 | 5 | **Yes (via Plan `17007`)** | Warranty Deed from Gary L., Paul E., and Mark R. Shackford to Livermore Legacy Trust (Trustees: Gary L., Paul E., and Mark E. Shackford). Conveys 3 parcels using 1934 True Meridian chain calls. Exempt from transfer tax (N.H. R.S.A. 78-B:2 XXII). |
| `4339-0154` | DEED | 2018-01-22 | 5 | Duplicate of `4345-0744` | Prior conveyance from Bessie B. Shackford Revocable Trust of 2004 to Gary L., Paul E., and Mark R. Shackford; identical 3 parcel descriptions. |
| `3516-0484` | DEED | 2008-05-13 | 38 of 224 reviewed | No | Verizon → FairPoint bulk utility easement/ROW transfer. Exhibit A rows 1–420 jump directly from Littleton (row 276) to Lyme (row 277) with no Livermore entries. |
| `4106-0462`, `4106-0396`, `3505-0534`, `3516-0484` pp. 39–224 | EASEMENT / VIEW DOCUMENT | — | — | Not provided | Not present in the local download batch. |

## Digitized Parcels

Built in `EPSG:6525` using Bowditch-adjusted traverses and exact non-overlapping vertex sharing between `T91-EXC2` and `T91-EXC2-P3`, then transformed to `EPSG:4326`:

- **`T91-EXC1`** (`EXC 1`, Parcel One / "House Lot"): `1.6506 ac` grid (`1.6509 ac` ground), `1.70 ac` deeded; traverse misclosure `0.0058 ft`, published `C4` check `0.0023 ft`, tie check from `Exc. 2 C1` `0.0068 ft`.
- **`T91-EXC2`** (`EXC 2`, Parcel Two net of Parcel Three): `9.9571 ac` grid (`9.9589 ac` ground); gross `Exc. 2` is `10.3014 ac` grid (`10.3032 ac` ground) vs `10.10 ac` deeded, traverse misclosure `0.0032 ft`, published `C3` check `0.0080 ft`.
- **`T91-EXC2-P3`** (`EXC 2 PARCEL 3`, former Campbell Lot `100' × 150'`): `0.3443 ac` grid (`0.3444 ac` ground). Both 2018 deeds recite cardinal easterly `100 ft` / northerly `150 ft` without bearings; Plan `17007` depicts the dashed rectangle as `150 ft` along `Exc. 2 C1→C4` by `100 ft` along `Exc. 2 C1→C2`.

## Usage

```bash
python3 src/nh_livermore/build_parcels.py
```

Database load and squash script lives in `acquire_db/nh_livermore_33009_plan_17007_20261227.sql`.
