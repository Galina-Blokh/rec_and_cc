// Release tooling only. Use WinTrust's verified file signer, never a catalog lookup.
using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Security.Cryptography.X509Certificates;

[assembly: DefaultDllImportSearchPaths(DllImportSearchPath.System32)]

namespace RecAndCC.Release
{
    public static class EmbeddedSignature
    {
        // wintrust.h. The provider structures below expose only the prefixes we read.
        [StructLayout(LayoutKind.Sequential)]
        private struct FileInfo
        {
            public int Size;
            public IntPtr Path, Handle, KnownSubject;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct SignatureSettings
        {
            public int Size, Index, Flags, SecondaryCount, VerifiedIndex;
            public IntPtr CryptoPolicy;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct TrustData
        {
            public int Size;
            public IntPtr Policy, Client;
            public int UI, RevocationChecks, Choice;
            public IntPtr File;
            public int Action;
            public IntPtr State, URL;
            public int ProviderFlags, UIContext;
            public IntPtr Settings;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct Signer
        {
            public int Size, TimeLow, TimeHigh, CertCount;
            public IntPtr Certificates;
            public int Type;
            public IntPtr SignerInfo;
            public int Error, CounterCount;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct Certificate
        {
            public int Size;
            public IntPtr Context;
            public int Commercial, TrustedRoot, SelfSigned, Test, RevokedReason, Confidence, Error;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct Blob
        {
            public int Size;
            public IntPtr Data;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct Algorithm
        {
            public IntPtr Oid;
            public Blob Parameters;
        }

        // CMSG_SIGNER_INFO has no size header. CRYPT_ATTRIBUTES is also a count and pointer.
        [StructLayout(LayoutKind.Sequential)]
        private struct SignerInfo
        {
            public int Version;
            public Blob Issuer, Serial;
            public Algorithm Hash, Encryption;
            public Blob EncryptedHash, Authenticated, Unauthenticated;
        }

        [DllImport("crypt32.dll", CharSet = CharSet.Unicode, ExactSpelling = true)]
        private static extern bool CryptQueryObject(int type, string path, int contents, int formats,
            int flags, IntPtr encoding, out int content, out int format, IntPtr store,
            out IntPtr message, IntPtr context);
        [DllImport("crypt32.dll", ExactSpelling = true)]
        private static extern bool CryptMsgGetParam(IntPtr message, int parameter, int index,
            [Out] byte[] data, ref int length);
        [DllImport("crypt32.dll", ExactSpelling = true)]
        private static extern bool CryptMsgClose(IntPtr message);

        [DllImport("wintrust.dll", ExactSpelling = true)]
        private static extern int WinVerifyTrust(IntPtr window, ref Guid action, ref TrustData data);
        [DllImport("wintrust.dll", ExactSpelling = true)]
        private static extern IntPtr WTHelperProvDataFromStateData(IntPtr state);
        [DllImport("wintrust.dll", ExactSpelling = true)]
        private static extern IntPtr WTHelperGetProvSignerFromChain(
            IntPtr provider, int index, bool counterSigner, int counterIndex);
        [DllImport("wintrust.dll", ExactSpelling = true)]
        private static extern IntPtr WTHelperGetProvCertFromChain(IntPtr signer, int index);

        private static T ReadPrefix<T>(IntPtr address) where T : struct
        {
            if (address == IntPtr.Zero || Marshal.ReadInt32(address) < Marshal.SizeOf(typeof(T)))
                throw new InvalidDataException("Incomplete WinTrust provider record.");
            return (T)Marshal.PtrToStructure(address, typeof(T));
        }

        // WinTrust can leave dwVerifiedSigIndex untouched. Always cross-check the actual
        // signature bytes in its signer state with signer 0 in the file's embedded CMS.
        private static void CheckPrimary(string path, IntPtr signerInfo)
        {
            if (signerInfo == IntPtr.Zero ||
                    Marshal.OffsetOf(typeof(SignerInfo), "EncryptedHash").ToInt32() != 88)
                throw new InvalidDataException("Missing or unsupported WinTrust signer record.");
            Blob signature = ((SignerInfo)Marshal.PtrToStructure(signerInfo, typeof(SignerInfo))).EncryptedHash;
            const int embedded = 10, binary = 1; // CERT_QUERY_CONTENT_PKCS7_SIGNED_EMBED, FORMAT_BINARY
            int content, format;
            IntPtr message;
            if (!CryptQueryObject(1, path, 1 << embedded, 1 << binary, 0, IntPtr.Zero,
                    out content, out format, IntPtr.Zero, out message, IntPtr.Zero) || message == IntPtr.Zero)
                throw new InvalidDataException("Cannot read embedded signature.");
            try {
                const int signerCount = 5, encryptedDigest = 27; // CMSG_SIGNER_COUNT_PARAM, CMSG_ENCRYPTED_DIGEST
                var count = new byte[4];
                int size = count.Length;
                if (content != embedded || format != binary ||
                        !CryptMsgGetParam(message, signerCount, 0, count, ref size) ||
                        size != count.Length || BitConverter.ToInt32(count, 0) != 1)
                    throw new InvalidDataException("Expected one top-level embedded signer.");
                size = 0;
                if (!CryptMsgGetParam(message, encryptedDigest, 0, null, ref size) ||
                        size < 1 || size > 65536 || signature.Size != size || signature.Data == IntPtr.Zero)
                    throw new InvalidDataException("Invalid embedded signature length.");
                var digest = new byte[size];
                if (!CryptMsgGetParam(message, encryptedDigest, 0, digest, ref size) || size != digest.Length)
                    throw new InvalidDataException("Cannot read primary signature bytes.");
                for (int i = 0; i < size; ++i)
                    if (digest[i] != Marshal.ReadByte(signature.Data, i))
                        throw new InvalidDataException("WinTrust verified a different signature.");
            } finally {
                CryptMsgClose(message);
            }
        }

        private static byte[] Leaf(IntPtr provider, string primaryPath)
        {
            bool timestamp = primaryPath == null;
            IntPtr address = WTHelperGetProvSignerFromChain(provider, 0, timestamp, 0);
            Signer signer = ReadPrefix<Signer>(address);
            if (signer.Error != 0 || signer.CertCount < 1 || signer.Certificates == IntPtr.Zero)
                throw new InvalidDataException("Invalid WinTrust signer chain.");
            if (!timestamp && signer.CounterCount != 1)
                throw new InvalidDataException("Expected exactly one timestamp countersigner.");
            if (!timestamp)
                CheckPrimary(primaryPath, signer.SignerInfo);
            Certificate cert = ReadPrefix<Certificate>(WTHelperGetProvCertFromChain(address, 0));
            if (cert.Error != 0 || cert.Context == IntPtr.Zero)
                throw new InvalidDataException("Invalid WinTrust leaf certificate.");
            using (var leaf = new X509Certificate2(cert.Context))
                return leaf.RawData;
        }

        public static byte[][] Read(FileStream stream)
        {
            var action = new Guid("00AAC56B-CD44-11D0-8CC2-00C04FC295EE"); // GENERIC_VERIFY_V2
            var file = new FileInfo {
                Size = Marshal.SizeOf(typeof(FileInfo)), Handle = stream.SafeFileHandle.DangerousGetHandle()
            };
            var settings = new SignatureSettings {
                Size = Marshal.SizeOf(typeof(SignatureSettings)),
                Flags = 3, // WSS_VERIFY_SPECIFIC | WSS_GET_SECONDARY_SIG_COUNT
                Index = 0, VerifiedIndex = -1
            };
            var data = new TrustData {
                Size = Marshal.SizeOf(typeof(TrustData)), UI = 2, // WTD_UI_NONE
                RevocationChecks = 1, // WTD_REVOKE_WHOLECHAIN
                ProviderFlags = 0x80, // WTD_REVOCATION_CHECK_CHAIN_EXCLUDE_ROOT
                Choice = 1, Action = 1 // WTD_CHOICE_FILE, WTD_STATEACTION_VERIFY
            };
            try {
                file.Path = Marshal.StringToHGlobalUni(stream.Name);
                data.File = Marshal.AllocHGlobal(file.Size);
                data.Settings = Marshal.AllocHGlobal(settings.Size);
                Marshal.StructureToPtr(file, data.File, false);
                Marshal.StructureToPtr(settings, data.Settings, false);
                try {
                    int result = WinVerifyTrust(new IntPtr(-1), ref action, ref data);
                    if (result != 0)
                        throw new InvalidDataException(String.Format(
                            "Invalid primary embedded Authenticode signature (0x{0:X8}).", result));
                    if (data.State == IntPtr.Zero)
                        throw new InvalidDataException("Missing primary embedded Authenticode state.");
                    int index = ReadPrefix<SignatureSettings>(data.Settings).VerifiedIndex;
                    if (index != 0 && index != -1)
                        throw new InvalidDataException(String.Format(
                            "Unexpected embedded Authenticode signature index (0x{0:X8}).", index));
                    IntPtr provider = WTHelperProvDataFromStateData(data.State);
                    if (provider == IntPtr.Zero)
                        throw new InvalidDataException("WinTrust provider state unavailable.");
                    return new[] { Leaf(provider, stream.Name), Leaf(provider, null) };
                } finally {
                    data.Action = 2; // WTD_STATEACTION_CLOSE
                    WinVerifyTrust(new IntPtr(-1), ref action, ref data);
                }
            } finally {
                Marshal.FreeHGlobal(data.Settings);
                Marshal.FreeHGlobal(data.File);
                Marshal.FreeHGlobal(file.Path);
                GC.KeepAlive(stream);
            }
        }
    }
}
