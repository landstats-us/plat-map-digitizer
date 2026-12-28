-- Ingest digitized Hartland, ME parcels (acquire.hartland_me) into Somerset County (23025)
-- and run squash -> merge -> enrich -> statistics -> publish.
--
-- Apply:
--   psql -U claude -h graybase -d landstats -v ON_ERROR_STOP=1 -f /mnt/big2/home/tjwebb/workspace/landstats/plat-map-digitizer/src/me_hartland/ingest_23025.sql

\set ON_ERROR_STOP on
set statement_timeout = '0';
set lock_timeout = '600s';

-- 1. Stage into combine.parcel_harmonize_target_23025 (idempotent for source_table='hartland_me')
begin;
select pg_advisory_xact_lock(hashtext('handler.county_post_merge_writes'), hashtext('23025'));
select pg_advisory_xact_lock(hashtext('combine.parcel_merge_into_squash'), hashtext('23025'));

delete from combine.parcel_harmonize_target_23025
where source_table = 'hartland_me';

with parsed as (
    select
        f.*,
        regexp_match(
            f.mailing_addr,
            '^(.*),\s*([A-Za-z .''-]+?),?\s+([A-Z]{2}),?\s+(\d{5}(?:[- ]\d{4})?)(?:,.*)?$'
        ) as m_addr,
        regexp_match(f.deed_ref, '\mB(\d+)P(\d+)\M') as m_bp,
        regexp_match(f.deed_ref, '(\d{2}/\d{2}/\d{4})') as m_dt
    from acquire.hartland_me f
)
insert into combine.parcel_harmonize_target_23025 (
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
    imprvalue,
    landvalue,
    totalvalue,
    taxacres,
    calcarea,
    book,
    page,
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
    combine.generate_landrecid(f.parcelid, f.geom, '23025'),
    f.parcelid,
    '31740 ' || f.parcelid,
    coalesce(f.map_lot_raw, f.parcelid),
    f.map_lot_raw,
    f.tax_account::text,
    '23025',
    '23',
    '025',
    'Somerset',
    '31740',
    'Hartland',
    2027,
    f.building_value::bigint,
    f.land_value::bigint,
    f.total_value::bigint,
    coalesce(nullif(f.taxacres, 0), f.calcacres),
    st_area(f.geom::geography),
    f.m_bp[1],
    f.m_bp[2],
    case
        when f.m_dt is not null then to_date(f.m_dt[1], 'MM/DD/YYYY')
        else null
    end,
    nullif(btrim(f.owner), ''),
    coalesce(nullif(btrim(f.m_addr[1]), ''), nullif(btrim(f.mailing_addr), '')),
    nullif(btrim(f.m_addr[2]), ''),
    nullif(btrim(f.m_addr[3]), ''),
    nullif(replace(btrim(f.m_addr[4]), ' ', '-'), ''),
    nullif(btrim(f.situs_addr), ''),
    'HARTLAND',
    'ME',
    '04943',
    case
        when f.exemptions is not null and array_length(f.exemptions, 1) > 0 then
            (
                select nullif(array_agg(distinct mapped)::combine.parcel_exemption_type[], '{}'::combine.parcel_exemption_type[])
                from (
                    select case
                        when e ~* 'HOMESTEAD' then 'HOMESTEAD'
                        when e ~* 'WIDOW' then 'SURVIVING_SPOUSE'
                        when e ~* '\bVET' then 'VETERAN'
                        when e ~* 'MUNICIP|TOWN|GOV' then 'GOVERNMENT'
                        when e ~* 'CHURCH|RELIG|PARSON' then 'RELIGIOUS'
                        when e ~* 'FRATERNAL|CHARIT|BENEV' then 'CHARITABLE'
                        when e ~* 'BLIND|DISAB' then 'DISABILITY'
                        when e ~* 'LITERARY|SCIENTI|EDUCAT|SCHOOL' then 'EDUCATIONAL'
                        when e ~* 'SOLAR' then 'RENEWABLE_ENERGY'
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
    'hartland_me',
    300,
    f.lot,
    st_centroid(f.geom),
    st_pointonsurface(f.geom),
    f.geom,
    jsonb_strip_nulls(jsonb_build_object(
        'me_hartland_map', f.map,
        'source_page', f.source_page,
        'source_sheets', f.source_sheets,
        'tax_account', f.tax_account,
        'calcacres', f.calcacres,
        'area_ratio', f.area_ratio,
        'tax_amount', f.tax_amount,
        'exempt_value', f.exempt_value,
        'exemptions_raw', f.exemptions,
        'deed_ref', f.deed_ref,
        'tax_roll_match', f.tax_roll_match,
        'secondary_accounts', f.secondary_accounts,
        'label_raw', f.label_raw,
        'label_verified', f.label_verified,
        'note', f.note,
        'tax_roll_url', f.tax_roll_url
    ))::json
from parsed f;

select count(*) as staged_hartland_me,
       count(ownername) as with_owner,
       count(ownercity) as with_ownercity,
       count(totalvalue) as with_totalvalue,
       count(exemption) as with_exemption,
       count(book) as with_book,
       count(saledate) as with_saledate
from combine.parcel_harmonize_target_23025
where source_table = 'hartland_me';
commit;

-- 2. Merge into squash (strictness=2: additive only, never deletes other Somerset County towns)
call combine.parcel_merge_into_squash('23025', 'hartland_me', 2);

-- 3. Enrich
call combine.parcel_enrich_parcel('23025', 'hartland_me');

-- 4. Update county product statistics & publish to publish.parcel_layer
call catalog.update_county_product_statistics('23025');
call publish.parcel_publish_enriched_geoid('23025');
