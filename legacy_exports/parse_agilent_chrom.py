import os, glob, zipfile, xml.etree.ElementTree as ET, pandas as pd, numpy as np, math, re, argparse

NS = {'a':'urn:schemas-agilent-com:acaml21'}

def safe_float(x):
    if x is None:
        return None
    try:
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return np.nan
        return v
    except Exception:
        return None

def split_prefix_date(folder):
    m = re.search(r'^(?P<prefix>.*?)(?P<date>\d{1,2}-\d{1,2}-\d{2})(?P<suffix>.*)$', folder)
    if m:
        return m.group('prefix').strip(), m.group('date'), m.group('suffix').strip()
    return folder.strip(), None, None

def parse_meta(acaml_file):
    root = ET.parse(acaml_file).getroot()
    info = {
        'description': root.findtext('.//a:DocInfo/a:Description', default='', namespaces=NS),
        'creation_date': root.findtext('.//a:DocInfo/a:CreationDate', default='', namespaces=NS)
    }
    for cf in root.findall('.//a:CustomField', NS):
        if cf.attrib.get('Name') == 'InjectionMetaDataItems':
            xml_child = cf.find('a:Xml', NS)
            if xml_child is not None and len(xml_child):
                arr = xml_child[0]
                inj = arr[0] if len(arr) else arr
                info.update({
                    'sample_name': inj.attrib.get('SampleName'),
                    'sample_type': inj.attrib.get('SampleType'),
                    'inj_datetime': inj.attrib.get('InjectionAcqDateTime'),
                    'instrument_name': inj.attrib.get('InstrumentName'),
                    'acq_method': inj.attrib.get('AcqMethodName'),
                    'da_method': inj.attrib.get('DaMethodName'),
                    'dil': inj.findtext('Dil'),
                    'mult': inj.findtext('Mult'),
                })
                sa = inj.find('SampleAmount')
                if sa is not None:
                    info['sample_amount'] = safe_float(sa.attrib.get('val'))
                    info['sample_amount_unit'] = sa.attrib.get('unit')
            break
    return info

def parse_folder(folder):
    base = os.path.basename(folder).replace('.sirslt','')
    info = {'folder': base}
    acaml_files = glob.glob(os.path.join(folder, '*.acaml'))
    rx_files = glob.glob(os.path.join(folder, '*.rx'))
    if acaml_files:
        try:
            info.update(parse_meta(acaml_files[0]))
        except Exception as e:
            info['parse_error_acaml'] = str(e)

    if not rx_files:
        return []

    with zipfile.ZipFile(rx_files[0]) as z:
        xml_bytes = z.read('Base/InjectionACAML')
    root = ET.fromstring(xml_bytes)

    peak_by_id = {}
    for peak in root.findall('.//a:Peak', NS):
        peak_by_id[peak.attrib.get('id')] = {
            'peak_retention_time': safe_float(peak.find('a:RetentionTime', NS).attrib.get('val') if peak.find('a:RetentionTime', NS) is not None else None),
            'peak_area_percent': safe_float(peak.find('a:AreaPercent', NS).attrib.get('val') if peak.find('a:AreaPercent', NS) is not None else None),
            'peak_height_percent': safe_float(peak.find('a:HeightPercent', NS).attrib.get('val') if peak.find('a:HeightPercent', NS) is not None else None),
        }

    rows = []
    for ic in root.findall('.//a:InjectionCompound', NS):
        name = ic.findtext('a:CompoundName', default='', namespaces=NS).strip()
        if not name:
            continue
        amount_el = ic.find('a:Amount', NS)
        conc_el = ic.find('a:Concentration', NS)
        area_el = ic.find('a:Area', NS)
        height_el = ic.find('a:Height', NS)
        peak_id_el = ic.find('.//a:Qualified/a:Peaks/a:Peak_ID', NS)

        row = dict(info)
        row.update({
            'compound': name,
            'amount': safe_float(amount_el.attrib.get('val') if amount_el is not None else None),
            'amount_unit': amount_el.attrib.get('unit') if amount_el is not None else None,
            'concentration': safe_float(conc_el.attrib.get('val') if conc_el is not None else None),
            'concentration_unit': conc_el.attrib.get('unit') if conc_el is not None else None,
            'area': safe_float(area_el.attrib.get('val') if area_el is not None else None),
            'height': safe_float(height_el.attrib.get('val') if height_el is not None else None),
            'expected_rt': safe_float(ic.find('a:ExpectedRetTime', NS).attrib.get('val') if ic.find('a:ExpectedRetTime', NS) is not None else None),
            'corr_expected_rt': safe_float(ic.find('a:CorrExpectedRetTime', NS).attrib.get('val') if ic.find('a:CorrExpectedRetTime', NS) is not None else None),
        })

        peak_id = peak_id_el.attrib.get('id') if peak_id_el is not None else None
        if peak_id and peak_id in peak_by_id:
            row.update(peak_by_id[peak_id])

        prefix, date_str, suffix = split_prefix_date(base)
        row['series'] = prefix.replace(' ', '')
        row['date_str'] = date_str
        row['suffix'] = suffix
        rows.append(row)

    return rows

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('results_dir', help='Directory with *.sirslt folders')
    parser.add_argument('--out', default='chromatografia_results_long.csv')
    args = parser.parse_args()

    folders = sorted(glob.glob(os.path.join(args.results_dir, '*.sirslt')))
    all_rows = []
    for folder in folders:
        all_rows.extend(parse_folder(folder))
    df = pd.DataFrame(all_rows)
    df.to_csv(args.out, index=False)
    print(f'Saved {len(df)} rows to {args.out}')

if __name__ == '__main__':
    main()
