# Schema and helper utilities for NSL-KDD dataset

# Column names of raw NSL-KDD KDDTrain+.txt and KDDTest+.txt
COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes",
    "dst_bytes", "land", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "logged_in", "num_compromised", "root_shell",
    "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "class", "difficulty_level"
]

CATEGORICAL_FEATURES = ["protocol_type", "service", "flag"]

NUMERIC_FEATURES = [col for col in COLUMNS if col not in CATEGORICAL_FEATURES + ["class", "difficulty_level"]]

# Broad attack categories mapping
ATTACK_MAP = {
    # DoS
    "back": "DoS",
    "land": "DoS",
    "neptune": "DoS",
    "pod": "DoS",
    "smurf": "DoS",
    "teardrop": "DoS",
    "mailbomb": "DoS",
    "processtable": "DoS",
    "udpstorm": "DoS",
    "apache2": "DoS",
    "worm": "DoS",
    
    # Probe
    "satan": "Probe",
    "ipsweep": "Probe",
    "nmap": "Probe",
    "portsweep": "Probe",
    "mscan": "Probe",
    "saint": "Probe",
    
    # R2L (Remote to Local)
    "guess_passwd": "R2L",
    "ftp_write": "R2L",
    "imap": "R2L",
    "multihop": "R2L",
    "phf": "R2L",
    "spy": "R2L",
    "warezclient": "R2L",
    "warezmaster": "R2L",
    "sendmail": "R2L",
    "named": "R2L",
    "snmpgetattack": "R2L",
    "snmpguess": "R2L",
    "xlock": "R2L",
    "xsnoop": "R2L",
    "httptunnel": "R2L",
    
    # U2R (User to Root)
    "buffer_overflow": "U2R",
    "loadmodule": "U2R",
    "perl": "U2R",
    "rootkit": "U2R",
    "sqlattack": "U2R",
    "xterm": "U2R",
    "ps": "U2R",
    
    # Normal
    "normal": "Normal"
}

FEATURE_DISPLAY_NAMES = {
    "duration": "Connection Duration",
    "protocol_type": "Protocol Type",
    "service": "Network Service",
    "flag": "TCP Connection Status Flag",
    "src_bytes": "Source-to-Dest Bytes",
    "dst_bytes": "Dest-to-Source Bytes",
    "land": "Land Attack Flag (same source/destination)",
    "wrong_fragment": "Malformed/Wrong Fragments",
    "urgent": "Urgent Packets",
    "hot": "Hot Indicator (system commands/files accessed)",
    "num_failed_logins": "Failed Login Attempts",
    "logged_in": "Login Status",
    "num_compromised": "Compromised Conditions",
    "root_shell": "Root Shell Access",
    "su_attempted": "SU Attempted",
    "num_root": "Root Access Operations",
    "num_file_creations": "File Creation Operations",
    "num_shells": "Shell Prompts Spawned",
    "num_access_files": "Access to Control Files",
    "num_outbound_cmds": "Outbound Commands",
    "is_host_login": "Host Login Attempt",
    "is_guest_login": "Guest Login Attempt",
    "count": "Connection Count (same host - past 2s)",
    "srv_count": "Service Connection Count (same service - past 2s)",
    "serror_rate": "SYN Error Rate (same host)",
    "srv_serror_rate": "SYN Error Rate (same service)",
    "rerror_rate": "REJ Error Rate (same host)",
    "srv_rerror_rate": "REJ Error Rate (same service)",
    "same_srv_rate": "Same Service Rate (same host)",
    "diff_srv_rate": "Different Service Rate (same host)",
    "srv_diff_host_rate": "Different Host Rate (same service)",
    "dst_host_count": "Dest Host Conn Count",
    "dst_host_srv_count": "Dest Host Service Conn Count",
    "dst_host_same_srv_rate": "Dest Host Same Service Rate",
    "dst_host_diff_srv_rate": "Dest Host Diff Service Rate",
    "dst_host_same_src_port_rate": "Dest Host Same Source Port Rate",
    "dst_host_srv_diff_host_rate": "Dest Host Service Diff Host Rate",
    "dst_host_serror_rate": "Dest Host SYN Error Rate",
    "dst_host_srv_serror_rate": "Dest Host Service SYN Error Rate",
    "dst_host_rerror_rate": "Dest Host REJ Error Rate",
    "dst_host_srv_rerror_rate": "Dest Host Service REJ Error Rate"
}

def map_attack_type(attack_str):
    """Map raw NSL-KDD attack label to general categories (DoS, Probe, R2L, U2R, Normal)"""
    # Clean string (sometimes it has a trailing dot)
    clean_str = attack_str.strip().lower().rstrip('.')
    return ATTACK_MAP.get(clean_str, "DoS" if "back" in clean_str or "land" in clean_str or "neptune" in clean_str or "pod" in clean_str or "smurf" in clean_str or "teardrop" in clean_str or "mailbomb" in clean_str or "processtable" in clean_str or "udpstorm" in clean_str or "apache2" in clean_str or "worm" in clean_str else "Normal")

def get_feature_description(feature_name, value, is_positive_impact):
    """
    Generate a plain English description of a feature's role in the prediction
    based on its SHAP impact direction and value.
    """
    desc = FEATURE_DISPLAY_NAMES.get(feature_name, feature_name)
    
    # We want to describe why this feature is pushing the model towards 'Attack' or 'Normal'
    impact_dir = "increases the likelihood of an ATTACK" if is_positive_impact else "indicates NORMAL traffic"
    
    # Feature specific detailed translations
    if feature_name in ["serror_rate", "srv_serror_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate"]:
        if float(value) > 0.5:
            return f"A high SYN error rate ({float(value)*100:.1f}%), consistent with a half-open connection flood (SYN flood) or active scanning."
        elif float(value) > 0.05:
            return f"Moderate SYN error rate ({float(value)*100:.1f}%), showing anomalies in TCP handshake."
            
    elif feature_name in ["rerror_rate", "srv_rerror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate"]:
        if float(value) > 0.5:
            return f"A high connection rejection rate ({float(value)*100:.1f}%), showing many refused connections (typical of a port sweep or closed port probing)."
            
    elif feature_name == "dst_host_same_src_port_rate":
        if float(value) > 0.7:
            return f"A high rate of connections from the same source port ({float(value)*100:.1f}%), which strongly suggests a sequential port scan or sweep."
            
    elif feature_name == "count":
        if float(value) > 100:
            return f"A very high volume of connections ({int(value)}) to the same host in a 2-second window, representing heavy automated traffic."
            
    elif feature_name == "srv_count":
        if float(value) > 100:
            return f"High service connection rate ({int(value)}), reflecting high density of requests targeting the same network service."

    elif feature_name == "dst_host_diff_srv_rate":
        if float(value) > 0.4:
            return f"Connecting to many different services on the destination host ({float(value)*100:.1f}%), characteristic of a service sweep."
            
    elif feature_name == "logged_in":
        if int(float(value)) == 0:
            return "No successful login session established, which is common in automated probes or pre-auth exploits."
        else:
            return "A successful login was established, typical for normal sessions or post-authentication compromises."
            
    elif feature_name == "hot":
        if float(value) > 0:
            return f"Accessing 'hot' indicators (like system file operations, directory creations, or security access points)."
            
    elif feature_name == "num_failed_logins":
        if float(value) > 0:
            return f"Multiple failed login attempts ({int(value)}), indicating active brute-force efforts."
            
    elif feature_name in ["root_shell", "su_attempted"]:
        if float(value) > 0:
            return "Root access or privilege escalation (su) attempt detected."
            
    elif feature_name == "wrong_fragment":
        if float(value) > 0:
            return f"Malformed or fragmented packets detected ({int(value)}), indicative of tearing attacks (e.g. Teardrop DoS)."
            
    elif feature_name == "same_srv_rate":
        if float(value) < 0.2:
            return f"Very low rate of connections to the same service ({float(value)*100:.1f}%), meaning traffic is scattered across multiple services (probe pattern)."
            
    # Fallback default description
    try:
        float_val = float(value)
        return f"{desc} (value: {float_val:.4f}) {impact_dir}."
    except ValueError:
        return f"{desc} (value: {value}) {impact_dir}."
