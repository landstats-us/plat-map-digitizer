-- Ingest digitized Edinburg, ME parcels (acquire.edinburg_me) into Penobscot County (23019)
-- including 2026 ValuationBook.PDF + Hamlin LandCard.aspx + BuildingCard.aspx enrichment,
-- and run squash -> merge -> enrich -> statistics -> publish.
--
-- Apply:
--   psql -U claude -h graybase -d landstats -v ON_ERROR_STOP=1 -f /mnt/big2/home/tjwebb/workspace/landstats/plat-map-digitizer/src/me_edinburg/ingest_23019.sql

\set ON_ERROR_STOP on
set statement_timeout = '0';
set lock_timeout = '600s';

-- 1. Stage into combine.parcel_harmonize_target_23019 (idempotent for source_table='edinburg_me')
begin;
select pg_advisory_xact_lock(hashtext('handler.county_post_merge_writes'), hashtext('23019'));
select pg_advisory_xact_lock(hashtext('combine.parcel_merge_into_squash'), hashtext('23019'));

delete from combine.parcel_harmonize_target_23019
where source_table = 'edinburg_me';

with parsed as (
    select
        f.*,
        regexp_match(
            f.mailing_addr,
            '^(.*),\s*([A-Za-z .''-]+?),?\s+([A-Z]{2}),?\s+(\d{5}(?:[- ]\d{4})?)(?:,.*)?$'
        ) as m_addr
    from acquire.edinburg_me f
)
insert into combine.parcel_harmonize_target_23019 (
    landrecid,
    parcelid,
    parcelid2,
    ogparcelid,
    ogparcelid2,
    taxacctnum,
    geoid,
    statefp,
    countyfp,
    countyname,
    cousubfp,
    cousubname,
    taxyear,
    usecode,
    usedesc,
    numbldgs,
    numfloors,
    bldgsqft,
    fullbaths,
    halfbaths,
    heating,
    roofcover,
    foundation,
    siding,
    imprvalue,
    landvalue,
    totalvalue,
    taxacres,
    calcarea,
    book,
    page,
    saleamt,
    saledate,
    ownername,
    owneraddr,
    ownercity,
    ownerstate,
    ownerzip,
    parceladdr,
    parcelcity,
    parcelstate,
    parcelzip,
    exemption,
    updated,
    sourceurl,
    source_table,
    source_priority,
    lot,
    centroid,
    surfpoint,
    geom,
    extras
)
select
    combine.generate_landrecid(f.parcelid, f.geom, '23019'),
    f.parcelid,
    coalesce(f.map_lot_raw, '22710 ' || f.parcelid),
    coalesce(f.map_lot_raw, f.parcelid),
    f.map_lot_raw,
    coalesce(nullif(btrim(f.cama_account), ''), f.tax_account::text),
    '23019',
    '23',
    '019',
    'Penobscot',
    '22710',
    'Edinburg',
    2026,
    nullif(btrim(f.property_type), ''),
    nullif(btrim(f.usedesc), ''),
    f.numbldgs,
    f.numfloors,
    f.bldgsqft,
    f.fullbaths,
    f.halfbaths,
    nullif(btrim(f.heating), ''),
    nullif(btrim(f.roofcover), ''),
    nullif(btrim(f.foundation), ''),
    nullif(btrim(f.siding), ''),
    f.building_value::bigint,
    f.land_value::bigint,
    f.total_value::bigint,
    coalesce(nullif(f.taxacres, 0), f.calcacres),
    st_area(f.geom::geography),
    nullif(btrim(f.book), ''),
    nullif(btrim(f.page), ''),
    f.sale_amt,
    f.sale_date,
    nullif(btrim(f.owner), ''),
    coalesce(nullif(btrim(f.m_addr[1]), ''), nullif(btrim(f.mailing_addr), '')),
    nullif(btrim(f.m_addr[2]), ''),
    nullif(btrim(f.m_addr[3]), ''),
    nullif(replace(btrim(f.m_addr[4]), ' ', '-'), ''),
    nullif(btrim(f.situs_addr), ''),
    'EDINBURG',
    'ME',
    '04448',
    case
        when f.exemptions is not null and array_length(f.exemptions, 1) > 0 then
            (
                select nullif(array_agg(distinct mapped)::combine.parcel_exemption_type[], '{}'::combine.parcel_exemption_type[])
                from (
                    select case
                        when e ~* 'HOMESTEAD' then 'HOMESTEAD'
                        when e ~* '\bVET' then 'VETERAN'
                        when e ~* 'MUNICIP|TOWN|GOV' then 'GOVERNMENT'
                        when e ~* 'CHURCH|RELIG|PARSON' then 'RELIGIOUS'
                        when e ~* 'FRATERNAL|CHARIT|BENEV' then 'CHARITABLE'
                        when e ~* 'WIDOW' then 'SURVIVING_SPOUSE'
                        when e ~* 'BLIND|DISAB' then 'DISABILITY'
                        when e ~* 'LITERARY|SCIENTI|EDUCAT|SCHOOL' then 'EDUCATIONAL'
                        else null
                    end::combine.parcel_exemption_type as mapped
                    from unnest(f.exemptions) as e
                ) m
                where mapped is not null
            )
        else null
    end,
    current_date,
    f.source_url,
    'edinburg_me',
    300,
    f.lot,
    st_centroid(f.geom),
    st_pointonsurface(f.geom),
    f.geom,
    jsonb_strip_nulls(jsonb_build_object(
        'me_edinburg_map', f.map,
        'source_page', f.source_page,
        'tax_account', f.tax_account,
        'cama_account', f.cama_account,
        'calcacres', f.calcacres,
        'area_ratio', f.area_ratio,
        'tax_amount', f.tax_amount,
        'exempt_value', f.exempt_value,
        'exemptions_raw', f.exemptions,
        'deed_ref', f.deed_ref,
        'tax_roll_match', f.tax_roll_match,
        'secondary_accounts', f.secondary_accounts,
        'cama_card', f.cama_card,
        'note', f.note,
        'source_sheets', f.source_sheets,
        'label_raw', f.label_raw,
        'label_verified', f.label_verified,
        'tax_roll_url', f.tax_roll_url
    ))::json
from parsed f;

select count(*) as staged_edinburg_me,
       count(ownername) as with_owner,
       count(parceladdr) as with_situs,
       count(totalvalue) as with_totalvalue,
       count(usecode) as with_usecode,
       count(bldgsqft) as with_sqft,
       count(numfloors) as with_floors,
       count(fullbaths) as with_fullbaths,
       count(halfbaths) as with_halfbaths,
       count(heating) as with_heating,
       count(roofcover) as with_roof,
       count(foundation) as with_foundation,
       count(siding) as with_siding,
       count(book) as with_book,
       count(saleamt) as with_saleamt,
       count(saledate) as with_saledate
from combine.parcel_harmonize_target_23019
where source_table = 'edinburg_me';
commit;

-- 2. Merge into squash (strictness=2: additive only, never deletes other Penobscot County towns)
call combine.parcel_merge_into_squash('23019', 'edinburg_me', 2);

-- 3. Enrich
call combine.parcel_enrich_parcel('23019', 'edinburg_me');

-- 4. Update county product statistics & publish to publish.parcel_layer
call catalog.update_county_product_statistics('23019');
call publish.parcel_publish_enriched_geoid('23019');
