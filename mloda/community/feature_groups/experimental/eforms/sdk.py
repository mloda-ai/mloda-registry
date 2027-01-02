"""The eForms SDK fields this package reads: identifier and XPath.

XPaths come from ``fields/fields.json`` (``xpathAbsolute``) of the eForms SDK 1.13.0
(https://github.com/OP-TED/eForms-SDK), by the Publications Office of the European Union, licensed
CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Only the XPath values are taken,
split at the lot prefix.
"""

from __future__ import annotations

SDK_VERSION = "eforms-sdk-1.13.0"

NS = {
    "cac": "urn:oasis:names:specification:ubl:schema:xsd:CommonAggregateComponents-2",
    "cbc": "urn:oasis:names:specification:ubl:schema:xsd:CommonBasicComponents-2",
    "efac": "http://data.europa.eu/p27/eforms-ubl-extension-aggregate-components/1",
    "efbc": "http://data.europa.eu/p27/eforms-ubl-extension-basic-components/1",
    "efext": "http://data.europa.eu/p27/eforms-ubl-extensions/1",
    "ext": "urn:oasis:names:specification:ubl:schema:xsd:CommonExtensionComponents-2",
}

LOT_PREFIX = "/*/cac:ProcurementProjectLot[cbc:ID/@schemeName='Lot']/"

XPATHS: dict[str, str] = {
    # per lot
    "BT-21-Lot": LOT_PREFIX + "cac:ProcurementProject/cbc:Name",
    "BT-27-Lot": LOT_PREFIX + "cac:ProcurementProject/cac:RequestedTenderTotal/cbc:EstimatedOverallContractAmount",
    "BT-131(d)-Lot": LOT_PREFIX + "cac:TenderingProcess/cac:TenderSubmissionDeadlinePeriod/cbc:EndDate",
    "BT-131(t)-Lot": LOT_PREFIX + "cac:TenderingProcess/cac:TenderSubmissionDeadlinePeriod/cbc:EndTime",
    "BT-1311(d)-Lot": LOT_PREFIX + "cac:TenderingProcess/cac:ParticipationRequestReceptionPeriod/cbc:EndDate",
    "BT-1311(t)-Lot": LOT_PREFIX + "cac:TenderingProcess/cac:ParticipationRequestReceptionPeriod/cbc:EndTime",
    "BT-262-Lot": LOT_PREFIX + "cac:ProcurementProject/cac:MainCommodityClassification/cbc:ItemClassificationCode",
    "BT-5071-Lot": LOT_PREFIX + "cac:ProcurementProject/cac:RealizedLocation/cac:Address/cbc:CountrySubentityCode",
    "BT-5141-Lot": LOT_PREFIX
    + "cac:ProcurementProject/cac:RealizedLocation/cac:Address/cac:Country/cbc:IdentificationCode",
    # per notice
    "BT-04-notice": "/*/cbc:ContractFolderID",
    "BT-05(a)-notice": "/*/cbc:IssueDate",
    "BT-757-notice": "/*/cbc:VersionID",
    "BT-758-notice": "/*/ext:UBLExtensions/ext:UBLExtension/ext:ExtensionContent/efext:EformsExtension"
    "/efac:Changes/efbc:ChangedNoticeIdentifier",
    "OPP-010-notice": "/*/ext:UBLExtensions/ext:UBLExtension/ext:ExtensionContent/efext:EformsExtension"
    "/efac:Publication/efbc:NoticePublicationID[@schemeName='ojs-notice-id']",
    "BT-27-Procedure": "/*/cac:ProcurementProject/cac:RequestedTenderTotal/cbc:EstimatedOverallContractAmount",
}

LOT_FIELDS = [
    "BT-21-Lot",
    "BT-27-Lot",
    "BT-131(d)-Lot",
    "BT-131(t)-Lot",
    "BT-1311(d)-Lot",
    "BT-1311(t)-Lot",
    "BT-262-Lot",
    "BT-5071-Lot",
    "BT-5141-Lot",
]
NOTICE_FIELDS = [
    "BT-04-notice",
    "BT-05(a)-notice",
    "BT-757-notice",
    "BT-758-notice",
    "OPP-010-notice",
    "BT-27-Procedure",
]

# ISO 3166 alpha-3 (BT-5141 country) -> NUTS country prefix (BT-5071 region); NUTS uses EL for Greece, UK for GB.
NUTS_PREFIX = {
    "AUT": "AT", "BEL": "BE", "BGR": "BG", "HRV": "HR", "CYP": "CY", "CZE": "CZ", "DNK": "DK", "EST": "EE",
    "FIN": "FI", "FRA": "FR", "DEU": "DE", "GRC": "EL", "HUN": "HU", "IRL": "IE", "ITA": "IT", "LVA": "LV",
    "LTU": "LT", "LUX": "LU", "MLT": "MT", "NLD": "NL", "POL": "PL", "PRT": "PT", "ROU": "RO", "SVK": "SK",
    "SVN": "SI", "ESP": "ES", "SWE": "SE", "NOR": "NO", "ISL": "IS", "LIE": "LI", "CHE": "CH", "GBR": "UK",
}  # fmt: skip
