-- Ingest official Swanville, ME April 2025 KMZ parcels (acquire.swanville_me) into Waldo County (23027)
-- and run squash -> merge -> enrich -> publish.
--
-- Apply:
--   psql -U claude -h graybase -d landstats -v ON_ERROR_STOP=1 -f /mnt/big2/home/tjwebb/workspace/landstats/plat-map-digitizer/src/me_swanville/ingest_23027.sql

\set ON_ERROR_STOP on
set statement_timeout = '0';
set lock_timeout = '120s';

-- 1. Stage into combine.parcel_harmonize_target_23027 (idempotent for source_table='swanville_me')
begin;
select pg_advisory_xact_lock(hashtext('handler.county_post_merge_writes'), hashtext('23027'));
select pg_advisory_xact_lock(hashtext('combine.parcel_merge_into_squash'), hashtext('23027'));

delete from combine.parcel_harmonize_target_23027
where source_table = 'swanville_me';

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
    yearbuilt,
    ownername,
    parceladdr,
    parcelcity,
    parcelstate,
    parcelzip,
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
    '75525 ' || f.parcelid,
    coalesce(f.map_lot_raw, f.parcelid),
    f.map_lot_raw,
    f.tax_account::text,
    '23027',
    '23',
    '027',
    'Waldo',
    '75525',
    'Swanville',
    2025,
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
    f.year_built,
    nullif(btrim(f.owner), ''),
    nullif(btrim(f.situs_addr), ''),
    'SWANVILLE',
    'ME',
    '04915',
    current_date,
    f.source_url,
    'swanville_me',
    300,
    f.lot,
    st_centroid(f.geom),
    st_pointonsurface(f.geom),
    f.geom,
    jsonb_strip_nulls(jsonb_build_object(
        'portal_url', f.portal_url,
        'prev_owner', nullif(btrim(f.prev_owner), ''),
        'exempt_value', f.exempt_value,
        'net_assess', f.net_assess,
        'deed_ref', f.deed_ref,
        'gis_acres', f.gis_acres,
        'zone_code', f.zone,
        'topography', f.topography,
        'utilities', f.utilities,
        'street_surface', f.street_surface,
        'softwood_acres', f.softwood_acres,
        'mixedwood_acres', f.mixedwood_acres,
        'hardwood_acres', f.hardwood_acres,
        'moho', f.moho,
        'upd_date', f.upd_date,
        'parts_dissolved', f.parts_dissolved
    ))::json
from acquire.swanville_me f;

select count(*) as staged_swanville_me,
       count(ownername) as with_owner,
       count(totalvalue) as with_totalvalue,
       count(parceladdr) as with_parceladdr,
       count(book) as with_book
from combine.parcel_harmonize_target_23027
where source_table = 'swanville_me';
commit;

-- 2. Merge into squash (strictness=2: additive only, never deletes other Waldo County towns)
call combine.parcel_merge_into_squash('23027', 'swanville_me', 2);

-- 3. Enrich
call combine.parcel_enrich_parcel('23027', 'swanville_me');

-- 4. Update county product statistics & publish to publish.parcel_layer
call catalog.update_county_product_statistics('23027');
call publish.parcel_publish_enriched_geoid('23027');
