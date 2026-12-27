-- Ingest digitized Frankfort, ME parcels (acquire.frankfort_me) into Waldo County (23027)
-- and run squash -> merge -> enrich -> refine -> publish.
--
-- Apply:
--   psql -U claude -h graybase -d landstats -v ON_ERROR_STOP=1 -f /mnt/big2/home/tjwebb/workspace/landstats/plat-map-digitizer/src/me_frankfort/ingest_23027.sql

\set ON_ERROR_STOP on
set statement_timeout = '0';
set lock_timeout = '120s';

-- 1. Stage into combine.parcel_harmonize_target_23027 (idempotent for source_table='frankfort_me')
begin;
select pg_advisory_xact_lock(hashtext('handler.county_post_merge_writes'), hashtext('23027'));
select pg_advisory_xact_lock(hashtext('combine.parcel_merge_into_squash'), hashtext('23027'));

delete from combine.parcel_harmonize_target_23027
where source_table = 'frankfort_me';

insert into combine.parcel_harmonize_target_23027 (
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
    combine.generate_landrecid(f.parcelid, f.geom, '23027'),
    f.parcelid,
    '26280 ' || f.parcelid,
    coalesce(f.map_lot_raw, f.parcelid),
    f.map_lot_raw,
    f.tax_account::text,
    '23027',
    '23',
    '027',
    'Waldo',
    '26280',
    'Frankfort',
    2026,
    f.building_value::bigint,
    f.land_value::bigint,
    f.total_value::bigint,
    f.taxacres,
    st_area(f.geom::geography),
    f.book,
    f.page,
    case
        when f.sale_date ~ '^\d{2}/\d{2}/\d{4}$' then to_date(f.sale_date, 'MM/DD/YYYY')
        else null
    end,
    nullif(btrim(f.owner), ''),
    nullif(btrim(f.owner_street), ''),
    nullif(btrim(f.owner_city), ''),
    nullif(btrim(f.owner_state), ''),
    nullif(btrim(f.owner_zip), ''),
    nullif(btrim(f.situs_addr), ''),
    'FRANKFORT',
    'ME',
    '04438',
    case
        when f.exemptions is not null and array_length(f.exemptions, 1) > 0 then
            (
                select nullif(array_agg(distinct mapped)::combine.parcel_exemption_type[], '{}'::combine.parcel_exemption_type[])
                from (
                    select case
                        when e ~* 'HOMESTEAD' then 'HOMESTEAD'
                        when e ~* '\bVET' then 'VETERAN'
                        when e ~* 'WIDOW' then 'SURVIVING_SPOUSE'
                        when e ~* 'BLIND|DISAB' then 'DISABILITY'
                        when e ~* 'LITERARY|SCIENTI|EDUCAT|SCHOOL' then 'EDUCATIONAL'
                        when e ~* 'RELIG|CHURCH|PARSON' then 'RELIGIOUS'
                        when e ~* 'CHARIT|BENEV' then 'CHARITABLE'
                        when e ~* 'MUNICIP|TOWN|GOV' then 'GOVERNMENT'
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
    'frankfort_me',
    300,
    f.lot,
    st_centroid(f.geom),
    st_pointonsurface(f.geom),
    f.geom,
    jsonb_strip_nulls(jsonb_build_object(
        'tax_roll_url', f.tax_roll_url,
        'tax_roll_match', f.tax_roll_match,
        'tax_amount', f.tax_amount,
        'exempt_value', f.exempt_value,
        'exemptions_raw', f.exemptions,
        'source_sheet', f.source_sheet,
        'source_sheets', f.source_sheets,
        'area_ratio', f.area_ratio,
        'deed_ref', f.deed_ref,
        'raw_label', f.raw_label,
        'confidence', f.confidence,
        'notes', nullif(f.notes, ''),
        'secondary_accounts', f.secondary_accounts,
        'owner_list', nullif(btrim(f.owner_list), '')
    ))::json
from acquire.frankfort_me f;

select count(*) as staged_frankfort_me,
       count(ownername) as with_owner,
       count(totalvalue) as with_totalvalue
from combine.parcel_harmonize_target_23027
where source_table = 'frankfort_me';
commit;

-- 2. Merge into squash (strictness=2: additive only, never deletes other Waldo County towns)
call combine.parcel_merge_into_squash('23027', 'frankfort_me', 2);

-- 3. Enrich
call combine.parcel_enrich_parcel('23027', 'frankfort_me');

-- 4. Refine (combine.parcel_refine currently references removed catalog.log_runtime_start(text, jsonb);
--    its refine_parcel_area and simplify_parcel_geom calls are commented out in the live proc body)
-- call combine.parcel_refine('23', '027');

-- 5. Update county product statistics & publish to publish.parcel_layer
call catalog.update_county_product_statistics('23027');
call publish.parcel_publish_enriched_geoid('23027');
