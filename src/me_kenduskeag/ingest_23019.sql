-- Ingest digitized Kenduskeag, ME parcels (acquire.kenduskeag_me) into Penobscot County (23019)
-- and run squash -> merge -> enrich -> statistics -> publish.
--
-- Apply:
--   psql -U claude -h graybase -d landstats -v ON_ERROR_STOP=1 -f /mnt/big2/home/tjwebb/workspace/landstats/plat-map-digitizer/src/me_kenduskeag/ingest_23019.sql

\set ON_ERROR_STOP on
set statement_timeout = '0';
set lock_timeout = '600s';

-- 1. Stage into combine.parcel_harmonize_target_23019 (idempotent for source_table='kenduskeag_me')
begin;
select pg_advisory_xact_lock(hashtext('handler.county_post_merge_writes'), hashtext('23019'));
select pg_advisory_xact_lock(hashtext('combine.parcel_merge_into_squash'), hashtext('23019'));

delete from combine.parcel_harmonize_target_23019
where source_table = 'kenduskeag_me';

with parsed as (
    select
        f.*,
        regexp_match(
            f.mailing_addr,
            '^(.*),\s*([A-Za-z .''-]+?),?\s+([A-Z]{2}),?\s+(\d{5}(?:[- ]\d{4})?)(?:,.*)?$'
        ) as m_addr,
        regexp_match(f.deed_ref, '\mB(\d+)P(\d+)\M') as m_bp,
        regexp_match(f.deed_ref, '(\d{2}/\d{2}/\d{4})') as m_dt
    from acquire.kenduskeag_me f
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
    combine.generate_landrecid(f.parcelid, f.geom, '23019'),
    f.parcelid,
    '36325 ' || f.parcelid,
    coalesce(f.map_lot_raw, f.parcelid),
    f.map_lot_raw,
    f.tax_account::text,
    '23019',
    '23',
    '019',
    'Penobscot',
    '36325',
    'Kenduskeag',
    2026,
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
    'KENDUSKEAG',
    'ME',
    '04450',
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
    'kenduskeag_me',
    300,
    f.lot,
    st_centroid(f.geom),
    st_pointonsurface(f.geom),
    f.geom,
    jsonb_strip_nulls(jsonb_build_object(
        'me_kenduskeag_map', f.map,
        'source_page', f.source_page,
        'tax_account', f.tax_account,
        'calcacres', f.calcacres,
        'map_acres', f.map_acres,
        'area_ratio', f.area_ratio,
        'is_multi_lot', f.is_multi_lot,
        'tax_amount', f.tax_amount,
        'exempt_value', f.exempt_value,
        'exemptions_raw', f.exemptions,
        'deed_ref', f.deed_ref,
        'tax_roll_match', f.tax_roll_match,
        'secondary_accounts', f.secondary_accounts,
        'label_raw', f.label_raw,
        'label_verified', f.label_verified,
        'tax_roll_url', f.tax_roll_url
    ))::json
from parsed f;

select count(*) as staged_kenduskeag_me,
       count(ownername) as with_owner,
       count(ownercity) as with_ownercity,
       count(totalvalue) as with_totalvalue,
       count(exemption) as with_exemption,
       count(book) as with_book,
       count(saledate) as with_saledate
from combine.parcel_harmonize_target_23019
where source_table = 'kenduskeag_me';
commit;

-- 2. Merge into squash (strictness=2: additive only, never deletes other Penobscot County towns)
call combine.parcel_merge_into_squash('23019', 'kenduskeag_me', 2);

-- 3. Enrich
call combine.parcel_enrich_parcel('23019', 'kenduskeag_me');

-- 4. Update county product statistics & publish to publish.parcel_layer
call catalog.update_county_product_statistics('23019');
call publish.parcel_publish_enriched_geoid('23019');
